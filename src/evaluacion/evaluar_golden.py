"""Evalúa el golden y muestra un resumen por buscador y k, sin exportar archivos.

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
from src.datos.chroma_db import abrir_coleccion
from src.errors import ErrorAplicacion
from src.evaluacion.metricas_retrieval import metricas, resumir_metricas, validar_evidencia


# Las columnas se definen aquí; los cálculos quedan en metricas_retrieval.py.
INDICADORES = (
    ("precision", "Precision", ".1%", "Chunks con alguna evidencia, dividido por k. Las posiciones faltantes no suman aciertos."),
    ("recall", "Recall", ".1%", "Proporción de grupos de evidencia cubiertos por los chunks recuperados."),
    ("hit", "Hit", ".1%", "Proporción de preguntas con al menos una evidencia encontrada."),
    ("mrr", "MRR", ".3f", "Promedio del inverso de la posición del primer chunk con evidencia; sin acierto vale 0."),
)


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
    """Muestra los indicadores configurados, promediados por pregunta."""
    for k in valores_k:
        titulos = [f"{titulo}@{k}" for _, titulo, _, _ in INDICADORES]
        anchos = [max(12, len(titulo) + 2) for titulo in titulos]
        encabezado = f"{'Buscador':<12}{'Preguntas':>10}" + "".join(
            titulo.rjust(ancho) for titulo, ancho in zip(titulos, anchos)
        )
        print(f"\nk = {k}")
        print(encabezado)
        print("-" * len(encabezado))
        for nombre in ("bm25", "vectorial", "hibrida"):
            filas = [fila for fila in evaluaciones if fila["k"] == k and fila["buscador"] == nombre]
            resumen = resumir_metricas(filas)
            valores = [format(resumen[clave], formato) for clave, _, formato, _ in INDICADORES]
            print(f"{nombre:<12}{len(filas):>10}" + "".join(
                valor.rjust(ancho) for valor, ancho in zip(valores, anchos)
            ))

    print("\nReferencias de los indicadores:")
    for _, titulo, _, descripcion in INDICADORES:
        print(f"  {titulo}@k: {descripcion}")
    print("Los promedios usan las preguntas evaluadas, sin incluir las marcadas fuera_base=true.")
    print("La comparación busca frases de evidencia, normalizando espacios, mayúsculas y marcas Markdown simples.")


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
        print(f"Evaluando el golden con la colección {coleccion.name}...")
        evaluaciones = evaluar_golden(
            consultas, coleccion, valores_k=valores_k,
            candidatos=args.candidatos, constante=args.rrf_constant,
        )
        datos_coleccion = coleccion.metadata or {}
        excluidas = sum(consulta.get("fuera_base", False) for consulta in consultas)
        print("\n=== RESUMEN DE EVALUACIÓN DEL GOLDEN ===")
        print(f"Colección: {coleccion.name} | Estrategia: {datos_coleccion.get('estrategia', 'sin indicar')}")
        print(f"Modelo: {datos_coleccion.get('modelo', 'sin indicar')}")
        print(f"NPZ de origen: {datos_coleccion.get('indice', 'sin indicar')}")
        print(f"Golden: {args.archivo}")
        print(f"Preguntas: {len(consultas) - excluidas} evaluadas | {excluidas} excluidas | {len(consultas)} totales")
        print(f"Candidatos por buscador: {args.candidatos} | Constante RRF: {args.rrf_constant}")
        mostrar_resumen(evaluaciones, valores_k)
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar un embedding ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
