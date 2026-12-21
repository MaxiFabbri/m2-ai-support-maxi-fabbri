"""Evalúa BM25, búsqueda vectorial e híbrida contra las evidencias del golden.

Ejemplo desde la raíz:
python -m src.evaluar_golden --collection nubbix_openai_sections
"""

import argparse
import json
import re
from pathlib import Path
from statistics import mean

from src.buscar_bm25 import buscar_bm25
from src.buscar_chroma import buscar_vectorial
from src.buscar_hibrida import combinar_resultados
from src.errors import ErrorAplicacion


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
            evidencia = consulta.get("evidencia")
            if not isinstance(evidencia, list) or not evidencia or any(
                not isinstance(grupo, list) or not grupo or any(
                    not isinstance(frase, str) or not normalizar_texto(frase) for frase in grupo
                )
                for grupo in evidencia
            ):
                raise ValueError(f"La evidencia de {consulta['id']} debe ser una lista de listas de frases no vacías.")
            ids.add(consulta["id"])
            consultas.append(consulta)
    if not consultas:
        raise ValueError("El golden no contiene consultas.")
    return consultas


def normalizar_texto(texto):
    """Ignora mayúsculas, espacios repetidos y marcas Markdown simples."""
    texto = re.sub(r"[*`]", "", texto)
    return re.sub(r"\s+", " ", texto).strip().lower()


def cubre(texto, alternativas):
    """Una evidencia se cubre si alguna frase alternativa aparece en el chunk."""
    texto = normalizar_texto(texto)
    return any(normalizar_texto(frase) in texto for frase in alternativas)


def metricas(resultados, evidencia, k):
    """Recall mide cobertura de evidencias, no la cantidad de IDs coincidentes."""
    textos = [chunk["texto"] for chunk in resultados[:k]]
    cubiertas = sum(any(cubre(texto, grupo) for texto in textos) for grupo in evidencia)
    posicion = next((
        numero for numero, texto in enumerate(textos, start=1)
        if any(cubre(texto, grupo) for grupo in evidencia)
    ), None)
    return {
        "hit": 1.0 if posicion is not None else 0.0,
        "recall": cubiertas / len(evidencia),
        "rr": 1 / posicion if posicion is not None else 0.0,
    }


def evaluar_golden(consultas, coleccion, valores_k=(3, 5), candidatos=20, constante=60):
    """Recupera una vez por pregunta y reutiliza los rankings para todos los k."""
    if not consultas:
        raise ValueError("El golden no contiene consultas.")
    if not valores_k or any(type(k) is not int or k <= 0 for k in valores_k):
        raise ValueError("Los valores de k deben ser enteros mayores que cero.")
    if type(candidatos) is not int or candidatos < max(valores_k):
        raise ValueError("candidatos debe ser un entero mayor o igual que el mayor k.")
    if type(constante) is not int or constante < 1:
        raise ValueError("La constante RRF debe ser un entero mayor o igual que 1.")

    evaluaciones = []
    for numero, consulta in enumerate(consultas, start=1):
        print(f"\n[{numero}/{len(consultas)}] {consulta['id']}")
        pregunta = consulta["pregunta"]
        bm25 = buscar_bm25(pregunta, coleccion, k=candidatos)
        # Esta es la única generación del embedding para esta pregunta.
        vectorial = buscar_vectorial(pregunta, coleccion, k=candidatos)
        hibrida = combinar_resultados(bm25, vectorial, k=max(valores_k), constante=constante)
        rankings = {"bm25": bm25, "vectorial": vectorial, "hibrida": hibrida}
        for k in valores_k:
            for nombre, resultados in rankings.items():
                evaluaciones.append({
                    "id": consulta["id"], "buscador": nombre, "k": k,
                    **metricas(resultados, consulta["evidencia"], k),
                })
    return evaluaciones


def mostrar_resumen(evaluaciones, valores_k):
    """Promedia las métricas de todas las preguntas para cada método y k."""
    for k in valores_k:
        print(f"\nk = {k}")
        print(f"{'buscador':<12}{'hit':>7}{'recall':>8}{'MRR':>7}")
        print("-" * 34)
        for nombre in ("bm25", "vectorial", "hibrida"):
            filas = [fila for fila in evaluaciones if fila["k"] == k and fila["buscador"] == nombre]
            hit = mean(fila["hit"] for fila in filas)
            recall = mean(fila["recall"] for fila in filas)
            mrr = mean(fila["rr"] for fila in filas)
            print(f"{nombre:<12}{hit:>7.0%}{recall:>8.0%}{mrr:>7.2f}")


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
    raiz = Path(__file__).resolve().parents[1]
    directorio = raiz / args.db_path

    try:
        import chromadb
        from chromadb.errors import ChromaError
        from dotenv import load_dotenv
        from openai import OpenAIError
    except ImportError:
        parser.exit(1, "Falta una dependencia. Ejecutá: python -m pip install -r requirements.txt\n")

    try:
        consultas = cargar_golden(raiz / args.archivo)
        if not (directorio / "chroma.sqlite3").is_file():
            raise ValueError(f"No hay una base Chroma en {directorio}. Cargá primero un índice con ingest.cargar_chroma.")
        load_dotenv(raiz / ".env")
        cliente = chromadb.PersistentClient(path=str(directorio))
        coleccion = cliente.get_collection(args.collection, embedding_function=None)
        print(f"Colección: {coleccion.name} | Preguntas: {len(consultas)}")
        print(f"Candidatos por buscador: {args.candidatos} | Constante RRF: {args.rrf_constant}")
        evaluaciones = evaluar_golden(
            consultas, coleccion, valores_k=valores_k,
            candidatos=args.candidatos, constante=args.rrf_constant,
        )
        mostrar_resumen(evaluaciones, valores_k)
        print("\nHit: al menos una evidencia encontrada. Recall: proporción de evidencias cubiertas.")
        print("MRR: promedio del inverso de la posición del primer chunk con evidencia.")
        print("La comparación busca frases de evidencia en los textos, normalizando espacios, mayúsculas y marcas Markdown simples.")
    except ImportError:
        parser.exit(1, "Para el modelo local, instalá sus dependencias: python -m pip install -r requirements-local.txt\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar un embedding ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
