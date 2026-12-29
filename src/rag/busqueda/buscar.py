"""Selecciona uno de los buscadores existentes, sin duplicar sus algoritmos."""

from src.rag.busqueda.buscar_bm25 import buscar_bm25
from src.rag.busqueda.buscar_chroma import buscar_vectorial
from src.rag.busqueda.buscar_hibrida import buscar_hibrida


def buscar(pregunta, coleccion, metodo="hibrida", k=5, candidatos=20, constante=60):
    """Devuelve los mismos chunks y metadatos que el buscador seleccionado.

    La híbrida usa RRF: suma 1 / (constante + posición) por ranking.
    Los modelos de embeddings siempre provienen de la colección elegida.
    """
    if metodo == "bm25":
        return buscar_bm25(pregunta, coleccion, k=k)
    if metodo == "vectorial":
        return buscar_vectorial(pregunta, coleccion, k=k)
    if metodo == "hibrida":
        return buscar_hibrida(pregunta, coleccion, k=k, candidatos=candidatos, constante=constante)
    raise ValueError("El buscador debe ser hibrida, vectorial o bm25.")
