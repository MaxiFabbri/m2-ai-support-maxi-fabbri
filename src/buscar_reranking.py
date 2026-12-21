"""Búsqueda híbrida seguida de re-ranking local; no modifica Chroma.

Ejemplo desde la raíz:
python -m src.buscar_reranking "¿Cómo activo MFA?" --collection nubbix_openai_sections
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from src.buscar_hibrida import buscar_hibrida
from src.errors import ErrorAplicacion
from src.reranking import MODELO_RERANK, ReRankerLocal


def main():
    from dotenv import load_dotenv

    raiz = Path(__file__).resolve().parents[1]
    load_dotenv(raiz / ".env")
    parser = argparse.ArgumentParser(description="Reordena candidatos de la búsqueda híbrida con un cross-encoder local.")
    parser.add_argument("pregunta", help="Pregunta entre comillas.")
    parser.add_argument("--collection", required=True, help="Colección que contiene los textos y embeddings.")
    parser.add_argument("--k", type=int, default=5, help="Cantidad máxima de resultados finales (default: 5).")
    parser.add_argument("--candidatos", type=int, default=20, help="Candidatos híbridos a reordenar, al menos k (default: 20).")
    parser.add_argument("--model", default=os.getenv("RERANK_MODEL_ID", MODELO_RERANK).strip(), help="Cross-encoder; por defecto RERANK_MODEL_ID o el modelo multilingüe de la clase.")
    parser.add_argument("--max-length", type=int, default=512, help="Ventana total de pregunta + chunk, incluidos tokens especiales (default: 512).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if not args.pregunta.strip() or not args.model.strip():
        parser.error("La pregunta y el modelo deben tener contenido.")
    if args.k <= 0 or args.candidatos < args.k or args.max_length <= 0:
        parser.error("k y max-length deben ser positivos; candidatos debe ser al menos k.")
    directorio = raiz / args.db_path

    try:
        import chromadb
        from chromadb.errors import ChromaError
        from openai import OpenAIError
    except ImportError:
        parser.exit(1, "Falta una dependencia. Ejecutá: python -m pip install -r requirements-local.txt\n")

    try:
        if not (directorio / "chroma.sqlite3").is_file():
            raise ValueError(f"No hay una base Chroma en {directorio}. Cargá primero un índice con ingest.cargar_chroma.")
        cliente = chromadb.PersistentClient(path=str(directorio))
        coleccion = cliente.get_collection(args.collection, embedding_function=None)
        if coleccion.count() == 0:
            raise ValueError("La colección está vacía. Cargá primero un índice NPZ.")

        print(f"Cargando cross-encoder en CPU: {args.model} (la primera vez se descarga).")
        inicio = perf_counter()
        reordenador = ReRankerLocal(args.model, max_length=args.max_length)
        print(f"Carga del cross-encoder: {perf_counter() - inicio:.2f} s")

        # Pedimos el grupo completo a la híbrida. El top final se corta después
        # del cross-encoder, para que un candidato lejano pueda subir.
        print(f"\nColección: {coleccion.name} | Pregunta: {args.pregunta}")
        candidatos = buscar_hibrida(
            args.pregunta, coleccion, k=args.candidatos, candidatos=args.candidatos,
        )
        inicio = perf_counter()
        resultados = reordenador.reordenar(args.pregunta, candidatos, k=args.k)
        print(f"Re-ranking: {perf_counter() - inicio:.2f} s | Candidatos: {len(candidatos)} | Top final: {len(resultados)}")
        if not resultados:
            print("No hay candidatos para mostrar.")
            return

        ancho = max(22, max(len(chunk["id"]) for chunk in candidatos))
        print(f"\n{'Pos.':<5} {'Híbrida':<{ancho}} {'Re-ranking':<{ancho}} {'Origen':>7} {'Puntaje':>10}")
        for posicion, (antes, despues) in enumerate(zip(candidatos, resultados), start=1):
            print(f"{posicion:<5} {antes['id']:<{ancho}} {despues['id']:<{ancho}} {despues['posicion_original']:>7} {despues['puntaje_rerank']:>10.4f}")
        print("Origen indica la posición del chunk en el ranking híbrido completo.")
        print("El puntaje del cross-encoder sirve para ordenar estos candidatos; no es una probabilidad.")

        for posicion, chunk in enumerate(resultados, start=1):
            print(f"\n{'=' * 60}")
            print(f"{posicion}. {chunk['id']} | Antes: {chunk['posicion_original']} | Puntaje: {chunk['puntaje_rerank']:.4f}")
            print(f"\nTexto:\n{chunk['texto']}")
            print("\nMetadatos:")
            print(json.dumps(chunk["metadatos"], ensure_ascii=False, indent=2))
    except ImportError:
        parser.exit(1, "Falta una dependencia local. Ejecutá: python -m pip install -r requirements-local.txt\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar el embedding de la pregunta ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
