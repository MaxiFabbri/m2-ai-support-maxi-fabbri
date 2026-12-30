"""Ingesta completa: corpus -> chunks JSONL -> embeddings -> NPZ -> Chroma.

Desde la raíz: python -m ingest --strategy sections
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from chromadb.errors import ChromaError
from openai import OpenAIError

from ingest.cargar_chroma import cargar_en_chroma
from ingest.embeddings import crear_indice
from ingest.ingest import procesar_corpus
from ingest.resumen import guardar_resumen, mostrar_resumen, resumir_chunks
from src.compartido.datos.archivos_jsonl import cargar_chunks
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
    inicio_total = perf_counter()
    fecha = datetime.now(timezone.utc).isoformat()
    print("[1/3] Chunking y guardado del JSONL")
    inicio = perf_counter()
    archivo_chunks = procesar_corpus(corpus_dir, strategy, chunk_size, overlap)
    segundos_chunking = perf_counter() - inicio
    resumen = resumir_chunks(cargar_chunks(archivo_chunks))

    print("\n[2/3] Generación de embeddings y guardado del NPZ")
    metricas_embeddings = {}
    inicio = perf_counter()
    archivo_npz = crear_indice(archivo_chunks, proveedor=proveedor, metricas=metricas_embeddings)
    segundos_indice = perf_counter() - inicio

    print("\n[3/3] Carga en Chroma desde el NPZ")
    inicio = perf_counter()
    directorio = RAIZ / Path(db_path)
    coleccion = cargar_en_chroma(archivo_npz, directorio, archivo_npz.stem)
    registros = coleccion.count()
    segundos_chroma = perf_counter() - inicio

    resumen.update(
        fecha_inicio_utc=fecha,
        estado="completa",
        estrategia=strategy,
        parametros_chunking={"chunk_size": chunk_size, "overlap": overlap} if strategy == "fixed" else {},
        corpus=str(RAIZ / Path(corpus_dir)),
        coleccion=coleccion.name,
        registros_chroma=registros,
        npz_bytes=archivo_npz.stat().st_size,
        embeddings=metricas_embeddings,
        tiempos_segundos={
            "chunking": round(segundos_chunking, 4),
            "embeddings_y_npz": round(segundos_indice, 4),
            "carga_chroma": round(segundos_chroma, 4),
            # Hasta terminar la carga y el conteo; no incluye escribir/imprimir el resumen.
            "total": round(perf_counter() - inicio_total, 4),
        },
        archivos={"chunks": str(archivo_chunks), "npz": str(archivo_npz), "chroma": str(directorio)},
    )
    archivo_resumen = guardar_resumen(resumen, archivo_npz)
    mostrar_resumen(resumen, archivo_resumen)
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
