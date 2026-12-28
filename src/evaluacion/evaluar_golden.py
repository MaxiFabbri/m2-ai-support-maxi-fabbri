"""Evalúa BM25, búsqueda vectorial e híbrida contra las evidencias del golden.

Ejemplo desde la raíz:
python -m src.evaluacion.evaluar_golden --collection nubbix_openai_sections
"""

import argparse
import json
from pathlib import Path

from chromadb.errors import ChromaError
from dotenv import load_dotenv
from openai import OpenAIError

from src.busqueda.buscar_bm25 import buscar_bm25_preparado, preparar_bm25
from src.busqueda.buscar_chroma import buscar_vectorial
from src.busqueda.buscar_hibrida import combinar_resultados
from src.datos.archivos_jsonl import guardar_jsonl
from src.datos.chroma_db import abrir_coleccion
from src.errors import ErrorAplicacion
from src.evaluacion.metricas_retrieval import metricas, resumir_metricas, validar_evidencia


def cargar_golden(archivo):
    """Cada grupo de evidencia contiene una o más frases alternativas."""
    consultas = []
    ids = set()
    with Path(archivo).open(encoding="utf-8-sig") as entrada:
        for numero, linea in enumerate(entrada, start=1):
            if not linea.strip():
                continue
            try:
                consulta = json.loads(linea)
            except json.JSONDecodeError as error:
                raise ValueError(f"JSON inválido en la línea {numero} del golden.") from error
            if not isinstance(consulta, dict) or any(
                not isinstance(consulta.get(campo), str) or not consulta[campo].strip()
                for campo in ("id", "pregunta")
            ):
                raise ValueError(f"La línea {numero} debe tener id y pregunta con contenido.")
            if consulta["id"] in ids:
                raise ValueError(f"ID repetido en el golden: {consulta['id']}.")
            fuera_base = consulta.get("fuera_base", False)
            if type(fuera_base) is not bool:
                raise ValueError(f"fuera_base de {consulta['id']} debe ser true o false.")
            tipo = consulta.get("tipo", "sin_tipo")
            if not isinstance(tipo, str) or not tipo.strip():
                raise ValueError(f"El tipo de {consulta['id']} debe ser un texto no vacío.")
            if not fuera_base:
                try:
                    validar_evidencia(consulta.get("evidencia"))
                except ValueError as error:
                    raise ValueError(f"Evidencia inválida en {consulta['id']}: {error}") from error
            ids.add(consulta["id"])
            consultas.append(consulta)
    if not consultas:
        raise ValueError("El golden no contiene consultas.")
    return consultas


def evaluar_golden(consultas, coleccion, valores_k=(3, 5), candidatos=20, constante=60, where=None):
    """Prepara BM25 una vez y reutiliza los rankings para todos los k.

    where aplica el mismo prefiltro a BM25 y a la búsqueda vectorial.
    Las preguntas con fuera_base=true se excluyen de estas métricas.
    """
    consultas = [consulta for consulta in consultas if not consulta.get("fuera_base", False)]
    if not consultas:
        raise ValueError("El golden no contiene consultas dentro de la base para evaluar.")
    if not valores_k or any(type(k) is not int or k <= 0 for k in valores_k):
        raise ValueError("Los valores de k deben ser enteros mayores que cero.")
    if type(candidatos) is not int or candidatos < max(valores_k):
        raise ValueError("candidatos debe ser un entero mayor o igual que el mayor k.")
    if type(constante) is not int or constante < 1:
        raise ValueError("La constante RRF debe ser un entero mayor o igual que 1.")

    preparado_bm25 = preparar_bm25(coleccion, where=where)
    evaluaciones = []
    for numero, consulta in enumerate(consultas, start=1):
        print(f"\n[{numero}/{len(consultas)}] {consulta['id']}")
        pregunta = consulta["pregunta"]
        bm25 = buscar_bm25_preparado(pregunta, preparado_bm25, k=candidatos)
        # Esta es la única generación del embedding para esta pregunta.
        vectorial = buscar_vectorial(pregunta, coleccion, k=candidatos, where=where)
        hibrida = combinar_resultados(bm25, vectorial, k=max(valores_k), constante=constante)
        rankings = {"bm25": bm25, "vectorial": vectorial, "hibrida": hibrida}
        for k in valores_k:
            for nombre, resultados in rankings.items():
                evaluaciones.append({
                    "id": consulta["id"], "pregunta": pregunta,
                    "tipo": consulta.get("tipo", "sin_tipo"), "buscador": nombre, "k": k,
                    "ids_recuperados": [chunk["id"] for chunk in resultados[:k]],
                    **metricas(resultados, consulta["evidencia"], k),
                })
    return evaluaciones


def mostrar_resumen(evaluaciones, valores_k):
    """Promedia las métricas de todas las preguntas para cada método y k."""
    for k in valores_k:
        print(f"\nk = {k}")
        print(f"{'buscador':<12}{'precision':>10}{'hit':>7}{'recall':>8}{'MRR':>7}")
        print("-" * 44)
        for nombre in ("bm25", "vectorial", "hibrida"):
            filas = [fila for fila in evaluaciones if fila["k"] == k and fila["buscador"] == nombre]
            resumen = resumir_metricas(filas)
            print(
                f"{nombre:<12}{resumen['precision']:>10.0%}{resumen['hit']:>7.0%}"
                f"{resumen['recall']:>8.0%}{resumen['mrr']:>7.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description="Evalúa el golden con BM25, búsqueda vectorial e híbrida.")
    parser.add_argument("archivo", nargs="?", type=Path, default=Path("data/golden_nubbix.jsonl"), help="Golden JSONL (default: data/golden_nubbix.jsonl).")
    parser.add_argument("--collection", required=True, help="Colección a evaluar.")
    parser.add_argument("--k", type=int, nargs="+", default=[3, 5], help="Valores de k a evaluar (default: 3 5).")
    parser.add_argument("--candidatos", type=int, default=20, help="Candidatos por buscador, al menos el mayor k (default: 20).")
    parser.add_argument("--rrf-constant", type=int, default=60, help="Constante RRF, desde 1 (default: 60).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    valores_k = sorted(set(args.k))
    if min(valores_k) <= 0 or args.candidatos < max(valores_k) or args.rrf_constant < 1:
        parser.error("k debe ser positivo; candidatos debe ser al menos el mayor k; rrf-constant debe ser al menos 1.")
    raiz = Path(__file__).resolve().parents[2]
    directorio = raiz / args.db_path

    try:
        consultas = cargar_golden(raiz / args.archivo)
        coleccion = abrir_coleccion(args.collection, directorio)
        load_dotenv(raiz / ".env")
        print(f"Colección: {coleccion.name} | Preguntas: {len(consultas)}")
        print(f"Preguntas fuera de la base excluidas: {sum(consulta.get('fuera_base', False) for consulta in consultas)}")
        print(f"Candidatos por buscador: {args.candidatos} | Constante RRF: {args.rrf_constant}")
        evaluaciones = evaluar_golden(
            consultas, coleccion, valores_k=valores_k,
            candidatos=args.candidatos, constante=args.rrf_constant,
        )
        destino = raiz / "data/evaluaciones" / f"{args.collection}_{args.archivo.stem}.jsonl"
        guardar_jsonl(evaluaciones, destino)
        print(f"\nDetalle por pregunta guardado en: {destino}")
        mostrar_resumen(evaluaciones, valores_k)
        print("\nPrecision@k: cantidad de chunks con al menos una evidencia dividida por k; las posiciones faltantes no suman aciertos.")
        print("Hit: al menos una evidencia encontrada. Recall: proporción de evidencias cubiertas.")
        print("MRR: promedio del inverso de la posición del primer chunk con evidencia.")
        print("La comparación busca frases de evidencia en los textos, normalizando espacios, mayúsculas y marcas Markdown simples.")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar un embedding ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
