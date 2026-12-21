"""Combina BM25 y búsqueda vectorial con RRF sobre una misma colección.

Ejemplo desde la raíz:
python -m src.buscar_hibrida "¿Cómo activo MFA?" --collection nubbix_openai_sections
"""

import argparse
import json
from pathlib import Path

from src.buscar_bm25 import buscar_bm25
from src.buscar_chroma import buscar_vectorial
from src.errors import ErrorAplicacion
from src.rrf import fusion_rrf


def buscar_hibrida(pregunta, coleccion, k=5, candidatos=20, constante=60, where=None):
    """Recupera candidatos de ambos buscadores y devuelve el top-k fusionado."""
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise ValueError("La pregunta no puede estar vacía.")
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un número entero mayor que cero.")
    if type(candidatos) is not int or candidatos < k:
        raise ValueError("La cantidad de candidatos por buscador debe ser un entero mayor o igual que k.")
    if type(constante) is not int or constante < 1:
        raise ValueError("La constante de RRF debe ser un entero mayor o igual que 1.")

    # Reutilizamos los buscadores existentes. Solo la búsqueda vectorial
    # genera un embedding de la pregunta, con el modelo de la colección.
    bm25 = buscar_bm25(pregunta, coleccion, k=candidatos, where=where)
    vectorial = buscar_vectorial(pregunta, coleccion, k=candidatos, where=where)
    return combinar_resultados(bm25, vectorial, k=k, constante=constante)


def combinar_resultados(bm25, vectorial, k=5, constante=60):
    """Fusiona resultados ya recuperados; también se usa en la evaluación."""
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un número entero mayor que cero.")
    ids_bm25 = [chunk["id"] for chunk in bm25]
    ids_vectorial = [chunk["id"] for chunk in vectorial]
    ranking = fusion_rrf([ids_bm25, ids_vectorial], constante=constante)

    # Conservamos los textos y metadatos sin hacer otra consulta a Chroma.
    chunks = {chunk["id"]: chunk for chunk in bm25 + vectorial}
    posiciones_bm25 = {id_: posicion for posicion, id_ in enumerate(ids_bm25, start=1)}
    posiciones_vectorial = {id_: posicion for posicion, id_ in enumerate(ids_vectorial, start=1)}
    return [
        {
            "id": id_,
            "puntaje_rrf": puntaje,
            "posicion_bm25": posiciones_bm25.get(id_),
            "posicion_vectorial": posiciones_vectorial.get(id_),
            "texto": chunks[id_]["texto"],
            "metadatos": chunks[id_]["metadatos"],
        }
        for id_, puntaje in ranking[:k]
    ]


def main():
    parser = argparse.ArgumentParser(description="Combina BM25 y búsqueda vectorial mediante RRF.")
    parser.add_argument("pregunta", help="Pregunta entre comillas.")
    parser.add_argument("--collection", required=True, help="Colección que contiene los textos y vectores.")
    parser.add_argument("--k", type=int, default=5, help="Cantidad máxima de resultados finales (default: 5).")
    parser.add_argument("--candidatos", type=int, default=20, help="Máximo de candidatos por buscador, al menos k (default: 20).")
    parser.add_argument("--rrf-constant", type=int, default=60, help="Constante de la fórmula 1 / (constante + posición), desde 1 (default: 60).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if not args.pregunta.strip() or args.k <= 0:
        parser.error("La pregunta debe tener contenido y k debe ser mayor que cero.")
    if args.candidatos < args.k or args.rrf_constant < 1:
        parser.error("candidatos debe ser mayor o igual que k; rrf-constant debe ser al menos 1.")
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
        if not (directorio / "chroma.sqlite3").is_file():
            raise ValueError(f"No hay una base Chroma en {directorio}. Cargá primero un índice con ingest.cargar_chroma.")
        load_dotenv(raiz / ".env")
        cliente = chromadb.PersistentClient(path=str(directorio))
        coleccion = cliente.get_collection(args.collection, embedding_function=None)
        print(f"Colección: {coleccion.name} | Pregunta: {args.pregunta}")
        print(f"Hasta {args.candidatos} candidatos por buscador | Top final: {args.k} | Constante RRF: {args.rrf_constant}")
        resultados = buscar_hibrida(
            args.pregunta, coleccion, k=args.k,
            candidatos=args.candidatos, constante=args.rrf_constant,
        )
        print("\nMayor puntaje RRF significa mejor posición en la fusión.")
        print("— significa que el chunk no apareció entre los candidatos de ese buscador.")
        for posicion, chunk in enumerate(resultados, start=1):
            print(f"\n{'=' * 60}")
            print(f"{posicion}. {chunk['id']} | Puntaje RRF: {chunk['puntaje_rrf']:.6f}")
            bm25 = chunk["posicion_bm25"] or "—"
            vectorial = chunk["posicion_vectorial"] or "—"
            print(f"Posición original en BM25: {bm25} | Vectorial: {vectorial}")
            print(f"\nTexto:\n{chunk['texto']}")
            print("\nMetadatos:")
            print(json.dumps(chunk["metadatos"], ensure_ascii=False, indent=2))
        print(f"\nChunks recuperados: {len(resultados)}")
    except ImportError:
        parser.exit(1, "Para el modelo local, instalá sus dependencias: python -m pip install -r requirements-local.txt\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar el embedding ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
