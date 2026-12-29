"""Busca chunks en Chroma usando el modelo de embeddings de la colección.

Ejemplo desde la raíz:
python -m src.rag.busqueda.buscar_chroma "¿Cuántos días de vacaciones tengo?" --collection nubbix_openai_sections --k 5
"""

import argparse
import json
import math
from pathlib import Path

from chromadb.errors import ChromaError
from dotenv import load_dotenv
from openai import OpenAIError

from src.compartido.rutas import RAIZ
from src.compartido.datos.chroma_db import abrir_coleccion
from src.compartido.datos.embeddings import preparar_generador_embeddings
from src.compartido.errors import ErrorAplicacion


def generar_vector_pregunta(pregunta, metadatos):
    """Usa la configuración guardada en Chroma, sin elegir otro modelo."""
    return generar_vectores_preguntas([pregunta], metadatos)[0]


def generar_vectores_preguntas(preguntas, metadatos):
    """Genera un lote con el modelo y los parámetros de la colección."""
    modelo = metadatos.get("modelo")
    config_json = metadatos.get("embedding_config")
    if not isinstance(config_json, str) or not config_json.strip():
        raise ValueError("La colección debe indicar embedding_config como texto JSON con un provider explícito.")
    try:
        configuracion = json.loads(config_json)
    except json.JSONDecodeError as error:
        raise ValueError("embedding_config no contiene un JSON válido.") from error
    generar_vectores = preparar_generador_embeddings(modelo, configuracion, preguntas)
    print(f"Generando embeddings de {len(preguntas)} consulta(s): {configuracion['provider']} | {modelo}")
    return generar_vectores(preguntas)


def buscar_vectorial(pregunta, coleccion, k=5, where=None):
    """Busca los chunks más cercanos; where limita los candidatos por metadatos."""
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise ValueError("La pregunta no puede estar vacía.")
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un número entero mayor que cero.")
    cantidad = coleccion.count()
    if cantidad == 0:
        raise ValueError("La colección está vacía. Cargá primero un índice NPZ.")
    metadatos = coleccion.metadata or {}
    dimension = metadatos.get("dimension")
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("La colección no indica la dimensión de los embeddings.")

    vector = generar_vector_pregunta(pregunta, metadatos)
    return buscar_por_vector(vector, coleccion, k=k, where=where)


def buscar_por_vector(vector, coleccion, k=5, where=None):
    """Consulta Chroma con un vector ya generado con el modelo de la colección."""
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un número entero mayor que cero.")
    cantidad = coleccion.count()
    if cantidad == 0:
        raise ValueError("La colección está vacía. Cargá primero un índice NPZ.")
    dimension = (coleccion.metadata or {}).get("dimension")
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("La colección no indica la dimensión de los embeddings.")
    if len(vector) != dimension:
        raise ValueError(f"La pregunta generó {len(vector)} dimensiones, pero la colección requiere {dimension}.")
    if not all(math.isfinite(valor) for valor in vector) or not any(valor != 0 for valor in vector):
        raise ValueError("El embedding de la pregunta debe ser finito y distinto de cero.")

    # Solo enviamos el vector de la pregunta. Los del corpus ya están guardados.
    respuesta = coleccion.query(
        query_embeddings=[vector],
        n_results=min(k, cantidad),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    # Chroma agrupa los resultados por pregunta; aquí hicimos una sola.
    return [
        {"id": id_, "distancia": distancia, "texto": texto, "metadatos": meta}
        for id_, distancia, texto, meta in zip(
            respuesta["ids"][0], respuesta["distances"][0],
            respuesta["documents"][0], respuesta["metadatas"][0],
        )
    ]


def main():
    parser = argparse.ArgumentParser(description="Busca una pregunta en una colección de Chroma.")
    parser.add_argument("pregunta", help="Pregunta entre comillas.")
    parser.add_argument("--collection", required=True, help="Nombre usado al cargar el índice en Chroma.")
    parser.add_argument("--k", type=int, default=5, help="Cantidad máxima de chunks a mostrar (default: 5).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if not args.pregunta.strip() or args.k <= 0:
        parser.error("La pregunta debe tener contenido y k debe ser mayor que cero.")
    raiz = RAIZ
    directorio = raiz / args.db_path

    try:
        coleccion = abrir_coleccion(args.collection, directorio)
        load_dotenv(raiz / ".env")
        print(f"Colección: {coleccion.name} | Pregunta: {args.pregunta}")
        resultados = buscar_vectorial(args.pregunta, coleccion, args.k)
        print(f"\nChunks recuperados: {len(resultados)} | Menor distancia significa mayor cercanía.")
        for posicion, chunk in enumerate(resultados, start=1):
            print(f"\n{'=' * 60}")
            print(f"{posicion}. {chunk['id']} | Distancia: {chunk['distancia']:.4f}")
            print(f"\nTexto:\n{chunk['texto']}")
            print("\nMetadatos:")
            print(json.dumps(chunk["metadatos"], ensure_ascii=False, indent=2))
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar el embedding ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
