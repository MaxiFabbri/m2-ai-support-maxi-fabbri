"""Actualiza Chroma desde un JSONL, generando solo los embeddings necesarios.

Ejemplo desde la raíz:
python -m ingest.actualizar_chroma data/chunks/nubbix_sections.jsonl --collection nubbix_openai_sections
"""

import argparse
import json
import math
from pathlib import Path

from chromadb.errors import ChromaError
from dotenv import load_dotenv
from openai import OpenAIError

from ingest.comparar_chunks import comparar_chunks
from ingest.embeddings import generar_embeddings
from src.datos.archivos_jsonl import cargar_chunks
from src.datos.chroma_db import abrir_coleccion
from src.datos.embeddings import preparar_generador_embeddings, validar_config_embedding
from src.errors import ErrorAplicacion


def actualizar_en_chroma(chunks, coleccion, tamano_lote=16):
    """Agrega o actualiza los documentos completos incluidos en el JSONL.

    Los vectores se regeneran solo cuando el ID es nuevo o cambia hash_chunk.
    Los demás documentos de la colección quedan fuera de la actualización.
    """
    if type(tamano_lote) is not int or not 1 <= tamano_lote <= 32:
        raise ValueError("El tamaño del lote debe ser un entero entre 1 y 32.")
    metadatos_coleccion = coleccion.metadata or {}
    modelo = metadatos_coleccion.get("modelo")
    config_json = metadatos_coleccion.get("embedding_config")
    if not isinstance(config_json, str) or not config_json.strip():
        raise ValueError("La colección debe indicar embedding_config como texto JSON.")
    configuracion = json.loads(config_json)
    validar_config_embedding(modelo, configuracion)
    dimension = metadatos_coleccion.get("dimension")
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("La colección debe indicar la dimensión de los embeddings.")

    grupos = comparar_chunks(chunks, coleccion)
    print(f"Modelo de la colección: {modelo} | Proveedor: {configuracion['provider']}")
    print("Plan de actualización:")
    for nombre, registros in grupos.items():
        print(f"  {nombre.replace('_', ' ')}: {len(registros)}")
    if grupos["eliminados"]:
        raise ValueError(
            "Hay chunks anteriores ausentes del JSONL nuevo. Este comando "
            "todavía no elimina chunks; no se guardó ningún cambio."
        )

    # Validamos todos los metadatos antes de llamar al proveedor o escribir.
    for chunk in chunks:
        for clave, valor in chunk["metadatos"].items():
            if not isinstance(clave, str) or not clave or type(valor) not in (str, int, float, bool):
                raise ValueError("Los metadatos deben ser campos planos de texto, número o booleano, sin nulls.")
            if type(valor) is float and not math.isfinite(valor):
                raise ValueError("Los números de los metadatos deben ser finitos.")
    por_id = {chunk["id"]: chunk for chunk in chunks}
    for registro in grupos["modificados"] + grupos["solo_metadatos"]:
        if set(registro["campos_metadatos"]) - set(por_id[registro["id"]]["metadatos"]):
            raise ValueError(
                "Este comando permite agregar o cambiar metadatos, pero todavía "
                "no quitar campos. No se guardó ningún cambio."
            )

    con_embedding_nuevo = [
        por_id[registro["id"]]
        for registro in grupos["nuevos"] + grupos["modificados"]
    ]
    solo_metadatos = [por_id[registro["id"]] for registro in grupos["solo_metadatos"]]
    con_vectores = []
    if con_embedding_nuevo:
        print(f"Generando embeddings de {len(con_embedding_nuevo)} chunks nuevos o modificados.")
        generar_vectores = preparar_generador_embeddings(
            modelo, configuracion, [chunk["text"] for chunk in con_embedding_nuevo],
        )
        con_vectores = generar_embeddings(con_embedding_nuevo, generar_vectores, modelo, tamano_lote)
        for chunk in con_vectores:
            vector = chunk["embedding"]
            if len(vector) != dimension or not any(valor != 0 for valor in vector):
                raise ValueError("Los vectores nuevos deben coincidir con la dimensión de la colección y no ser nulos.")

    # Todos los embeddings necesarios ya están listos antes de la primera escritura.
    for inicio in range(0, len(con_vectores), tamano_lote):
        lote = con_vectores[inicio:inicio + tamano_lote]
        coleccion.upsert(
            ids=[chunk["id"] for chunk in lote],
            embeddings=[chunk["embedding"] for chunk in lote],
            documents=[chunk["text"] for chunk in lote],
            metadatas=[chunk["metadatos"] for chunk in lote],
        )
    for inicio in range(0, len(solo_metadatos), tamano_lote):
        lote = solo_metadatos[inicio:inicio + tamano_lote]
        # Sin documents ni embeddings, Chroma conserva el texto y el vector.
        coleccion.update(
            ids=[chunk["id"] for chunk in lote],
            metadatas=[chunk["metadatos"] for chunk in lote],
        )

    return {
        "embeddings_generados": len(con_vectores),
        "metadatos_actualizados": len(solo_metadatos),
        "sin_cambios": len(grupos["sin_cambios"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Actualiza Chroma con embeddings solo para chunks nuevos o modificados.")
    parser.add_argument("archivo", type=Path, help="JSONL con todos los chunks nuevos de cada documento a actualizar.")
    parser.add_argument("--collection", required=True, help="Colección existente que se actualizará.")
    parser.add_argument("--batch-size", type=int, default=16, help="Chunks por lote, entre 1 y 32 (default: 16).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if args.archivo.suffix.lower() != ".jsonl":
        parser.error("El archivo de entrada debe ser JSONL (.jsonl).")
    if not 1 <= args.batch_size <= 32:
        parser.error("batch-size debe estar entre 1 y 32.")
    raiz = Path(__file__).resolve().parents[1]

    try:
        chunks = cargar_chunks(raiz / args.archivo)
        coleccion = abrir_coleccion(args.collection, raiz / args.db_path)
        load_dotenv(raiz / ".env")
        print(f"Archivo: {args.archivo}\nColección: {coleccion.name}")
        resumen = actualizar_en_chroma(chunks, coleccion, tamano_lote=args.batch_size)
        print("\nActualización completada.")
        print(f"Embeddings generados: {resumen['embeddings_generados']}")
        print(f"Chunks actualizados solo en metadatos: {resumen['metadatos_actualizados']}")
        print(f"Chunks que ya estaban sin cambios: {resumen['sin_cambios']}")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar los embeddings ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
