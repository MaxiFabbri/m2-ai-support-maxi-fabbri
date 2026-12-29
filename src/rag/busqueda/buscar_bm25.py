"""Busca por palabras en los textos de Chroma y permite comparar con vectores.

Ejemplos desde la raíz:
python -m src.rag.busqueda.buscar_bm25 "¿Cómo activo MFA?" --collection nubbix_openai_sections
python -m src.rag.busqueda.buscar_bm25 "¿Cómo activo MFA?" --collection nubbix_openai_sections --comparar-vectorial
"""

import argparse
import math
from itertools import zip_longest
from pathlib import Path

from chromadb.errors import ChromaError
from dotenv import load_dotenv
from openai import OpenAIError

from src.compartido.rutas import RAIZ
from src.rag.busqueda.bm25 import BM25
from src.rag.busqueda.buscar_chroma import buscar_vectorial
from src.compartido.datos.chroma_db import abrir_coleccion
from src.compartido.errors import ErrorAplicacion


def preparar_bm25(coleccion, k1=1.5, b=0.75, where=None):
    """Lee los textos y prepara BM25 una vez sobre el corpus filtrado.

    El resultado se puede reutilizar para varias preguntas de la ejecución.
    Si cambia la colección, su contenido o el filtro, hay que prepararlo otra vez.
    """
    cantidad = coleccion.count()
    if cantidad == 0:
        raise ValueError("La colección está vacía. Cargá primero un índice NPZ.")
    datos = coleccion.get(limit=cantidad, where=where, include=["documents", "metadatas"])
    # Con pre-filtro, BM25 calcula sus estadísticas sobre el corpus filtrado.
    # BM25 usa solamente los textos; no lee ni genera vectores.
    indice = BM25(datos["documents"], k1=k1, b=b) if datos["ids"] else None
    return {"datos": datos, "indice": indice}


def buscar_bm25_preparado(pregunta, preparado, k=5):
    """Puntúa una pregunta con el índice preparado, sin volver a leer Chroma."""
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise ValueError("La pregunta no puede estar vacía.")
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un número entero mayor que cero.")
    indice = preparado["indice"]
    if indice is None:
        return []  # El prefiltro no seleccionó ningún chunk.
    datos = preparado["datos"]
    puntajes = indice.puntajes(pregunta)
    posiciones = sorted(range(len(puntajes)), key=lambda i: -puntajes[i])
    return [
        {
            "id": datos["ids"][i], "puntaje": puntajes[i],
            "texto": datos["documents"][i], "metadatos": datos["metadatas"][i],
        }
        for i in posiciones[:k] if puntajes[i] > 0
    ]


def buscar_bm25(pregunta, coleccion, k=5, k1=1.5, b=0.75, where=None):
    """Prepara y busca una pregunta; conserva el uso habitual y los prefiltros."""
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise ValueError("La pregunta no puede estar vacía.")
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un número entero mayor que cero.")
    preparado = preparar_bm25(coleccion, k1=k1, b=b, where=where)
    return buscar_bm25_preparado(pregunta, preparado, k=k)


def main():
    parser = argparse.ArgumentParser(description="Busca con BM25 y, opcionalmente, compara con búsqueda vectorial.")
    parser.add_argument("pregunta", help="Pregunta entre comillas.")
    parser.add_argument("--collection", required=True, help="Colección que contiene los textos del corpus.")
    parser.add_argument("--k", type=int, default=5, help="Cantidad máxima de resultados (default: 5).")
    parser.add_argument("--k1", type=float, default=1.5, help="Saturación de frecuencia: desde cero (default: 1.5).")
    parser.add_argument("--b", type=float, default=0.75, help="Ajuste por longitud: entre 0 y 1 (default: 0.75).")
    parser.add_argument("--comparar-vectorial", action="store_true", help="Agrega el ranking vectorial; genera el embedding de la pregunta con el modelo de la colección.")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if not args.pregunta.strip() or args.k <= 0:
        parser.error("La pregunta debe tener contenido y k debe ser mayor que cero.")
    if not math.isfinite(args.k1) or args.k1 < 0 or not math.isfinite(args.b) or not 0 <= args.b <= 1:
        parser.error("k1 debe ser finito y mayor o igual que cero; b debe estar entre 0 y 1.")
    raiz = RAIZ
    directorio = raiz / args.db_path

    try:
        coleccion = abrir_coleccion(args.collection, directorio)
        print(f"Colección: {coleccion.name} | Pregunta: {args.pregunta}")
        print(f"BM25: k1={args.k1} | b={args.b}")
        resultados = buscar_bm25(args.pregunta, coleccion, args.k, args.k1, args.b)

        if args.comparar_vectorial:
            load_dotenv(raiz / ".env")
            try:
                vectoriales = buscar_vectorial(args.pregunta, coleccion, args.k)
            except OpenAIError as error:
                parser.exit(1, f"OpenAI no pudo generar el embedding ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
            ancho = max([22] + [len(chunk["id"]) for chunk in resultados + vectoriales])
            print(f"\n{'Pos.':<5} {'BM25':<{ancho}} {'Puntaje':>10} | {'Vectorial':<{ancho}} {'Distancia':>10}")
            # BM25 puede devolver menos de k resultados si faltan coincidencias.
            for posicion, (a, b) in enumerate(zip_longest(resultados, vectoriales), start=1):
                izquierda = f"{a['id']:<{ancho}} {a['puntaje']:>10.4f}" if a else f"{'—':<{ancho}} {'—':>10}"
                derecha = f"{b['id']:<{ancho}} {b['distancia']:>10.4f}" if b else f"{'—':<{ancho}} {'—':>10}"
                print(f"{posicion:<5} {izquierda} | {derecha}")
            print("\nBM25: mayor puntaje es mejor. Vectorial: menor distancia es mejor.")
            print("Compará los IDs y sus posiciones: los puntajes de ambos métodos tienen escalas diferentes.")
        else:
            for posicion, chunk in enumerate(resultados, start=1):
                print(f"\n{'=' * 60}")
                print(f"{posicion}. {chunk['id']} | Puntaje BM25: {chunk['puntaje']:.4f}")
                print(f"\nTexto:\n{chunk['texto']}")
            print(f"\nChunks con coincidencias: {len(resultados)}. Mayor puntaje BM25 significa mayor relevancia léxica.")
        if not resultados:
            print("BM25 no encontró coincidencias con las palabras útiles de la pregunta.")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
