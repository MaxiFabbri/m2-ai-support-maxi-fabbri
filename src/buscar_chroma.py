"""Busca chunks en Chroma usando el modelo de embeddings de la colección.

Ejemplo desde la raíz:
python -m src.buscar_chroma "¿Cuántos días de vacaciones tengo?" --collection nubbix_openai_sections --k 5
"""

import argparse
import json
import math
from pathlib import Path

import chromadb
import tiktoken
from chromadb.errors import ChromaError
from dotenv import load_dotenv
from openai import OpenAIError

from src.errors import ErrorAplicacion
from src.llm.providers.local_provider import LocalProvider
from src.llm.providers.openai_provider import OpenAIProvider


def generar_vector_pregunta(pregunta, metadatos):
    """Usa la configuración guardada en Chroma, sin elegir otro modelo."""
    return generar_vectores_preguntas([pregunta], metadatos)[0]


def generar_vectores_preguntas(preguntas, metadatos):
    """Genera un lote con el modelo y los parámetros de la colección."""
    if not isinstance(preguntas, list) or not preguntas or any(
        not isinstance(texto, str) or not texto.strip() for texto in preguntas
    ):
        raise ValueError("Se requiere una lista no vacía de preguntas con contenido.")
    modelo = metadatos.get("modelo")
    if not isinstance(modelo, str) or not modelo.strip():
        raise ValueError("La colección no indica el modelo de embeddings.")
    config_json = metadatos.get("embedding_config")
    if not isinstance(config_json, str) or not config_json.strip():
        raise ValueError("La colección debe indicar embedding_config como texto JSON con un provider explícito.")
    try:
        configuracion = json.loads(config_json)
    except json.JSONDecodeError as error:
        raise ValueError("embedding_config no contiene un JSON válido.") from error
    if not isinstance(configuracion, dict):
        raise ValueError("embedding_config debe ser un objeto JSON.")
    proveedor = configuracion.get("provider")
    if proveedor not in ("openai", "local"):
        raise ValueError('embedding_config debe indicar provider = "openai" o "local". No se deduce a partir del modelo.')
    modelos_openai = {"text-embedding-3-small", "text-embedding-3-large"}

    if proveedor == "openai":
        if modelo not in modelos_openai:
            raise ValueError("La colección indica un modelo de OpenAI no admitido por el proyecto.")
        codificador = tiktoken.get_encoding("cl100k_base")
        if any(len(codificador.encode(texto, disallowed_special=())) > 8192 for texto in preguntas):
            raise ValueError("Una consulta supera 8192 tokens.")
        print(f"Generando embeddings de {len(preguntas)} consulta(s) con OpenAI: {modelo}")
        return OpenAIProvider().embed(preguntas, modelo)

    if proveedor == "local":
        ventana = configuracion.get("max_seq_length")
        if type(ventana) is not int or ventana <= 0:
            raise ValueError("La colección local no indica una ventana de entrada válida.")
        if configuracion.get("normalize_embeddings") is not True:
            raise ValueError("El proveedor local del proyecto requiere normalize_embeddings = true en la colección.")
        print(f"Cargando modelo local: {modelo} | Ventana: {ventana} tokens")
        # Sentence Transformers es opcional y se importa dentro de LocalProvider.
        try:
            generador = LocalProvider(modelo, ventana)
        except ImportError as error:
            raise ErrorAplicacion(
                "Para usar el modelo local, instalá sus dependencias: "
                "python -m pip install -r requirements-local.txt"
            ) from error
        largos = generador.contar_tokens(preguntas)
        cortadas = sum(largo > ventana for largo in largos)
        if cortadas:
            print(f"Se truncarán {cortadas}/{len(preguntas)} consultas a {ventana} tokens para generar sus embeddings.")
        return generador.embed(preguntas)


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
    raiz = Path(__file__).resolve().parents[1]
    directorio = raiz / args.db_path

    try:
        if not (directorio / "chroma.sqlite3").is_file():
            raise ValueError(f"No hay una base Chroma en {directorio}. Cargá primero un índice con ingest.cargar_chroma.")
        load_dotenv(raiz / ".env")
        cliente = chromadb.PersistentClient(path=str(directorio))
        # Abrimos una colección existente; este comando no crea colecciones.
        coleccion = cliente.get_collection(args.collection, embedding_function=None)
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
