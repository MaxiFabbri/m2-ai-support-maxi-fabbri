"""Ingesta completa: corpus -> chunks JSONL -> embeddings -> NPZ -> Chroma.

Desde la raíz: python -m ingest --strategy sections
"""

import argparse
from pathlib import Path

from chromadb.errors import ChromaError
from openai import OpenAIError

from ingest.cargar_chroma import cargar_en_chroma
from ingest.embeddings import crear_indice
from ingest.ingest import procesar_corpus
from src.compartido.errors import ErrorAplicacion
from src.compartido.rutas import RAIZ


def ejecutar_ingesta(
    strategy, chunk_size=120, overlap=30, proveedor=None,
    corpus_dir=Path("data/corpus"), db_path=Path("data/chroma"),
):
    """Encadena las etapas existentes y devuelve la colección persistida.

    La colección toma el nombre del NPZ, incluida su versión de archivo.
    Cada ingesta conserva los NPZ y las colecciones anteriores.
    """
    print("[1/3] Chunking y guardado del JSONL")
    archivo_chunks = procesar_corpus(corpus_dir, strategy, chunk_size, overlap)

    print("\n[2/3] Generación de embeddings y guardado del NPZ")
    archivo_npz = crear_indice(archivo_chunks, proveedor=proveedor)

    print("\n[3/3] Carga en Chroma desde el NPZ")
    directorio = RAIZ / Path(db_path)
    coleccion = cargar_en_chroma(archivo_npz, directorio, archivo_npz.stem)

    print("\nIngesta completa terminada.")
    print(f"Chunks: {archivo_chunks}")
    print(f"NPZ: {archivo_npz}")
    print(f"Base Chroma: {directorio}")
    print(f"Colección: {coleccion.name} | Registros: {coleccion.count()}")
    return coleccion


def main():
    parser = argparse.ArgumentParser(description="Procesa el corpus completo hasta cargar sus embeddings en Chroma.")
    parser.add_argument("--strategy", choices=["sections", "fixed"], required=True)
    parser.add_argument("--chunk-size", type=int, default=120, help="Tokens por ventana fija (default: 120).")
    parser.add_argument("--overlap", type=int, default=30, help="Tokens compartidos entre ventanas fijas (default: 30).")
    parser.add_argument("--provider", choices=["openai", "local"], help="Por defecto EMBEDDING_PROVIDER de config/config.toml; el modelo se lee de .env.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus"), help="Carpeta de documentos Markdown (default: data/corpus).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base persistida (default: data/chroma).")
    args = parser.parse_args()

    try:
        ejecutar_ingesta(
            args.strategy, args.chunk_size, args.overlap,
            proveedor=args.provider, corpus_dir=args.corpus_dir, db_path=args.db_path,
        )
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar los embeddings ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, EOFError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
