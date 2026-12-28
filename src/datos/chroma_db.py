"""Apertura compartida de las colecciones de Chroma usadas para buscar."""

from pathlib import Path

import chromadb


def abrir_coleccion(nombre, directorio):
    """Abre una colección existente con sus embeddings ya guardados."""
    directorio = Path(directorio)
    if not (directorio / "chroma.sqlite3").is_file():
        raise ValueError(
            f"No hay una base Chroma en {directorio}. "
            "Cargá primero un índice con ingest.cargar_chroma."
        )
    cliente = chromadb.PersistentClient(path=str(directorio))
    return cliente.get_collection(nombre, embedding_function=None)
