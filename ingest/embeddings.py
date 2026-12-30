"""Etapa de embeddings, independiente del chunking y de cualquier proveedor.

Flujo: cargar_chunks -> generar_embeddings -> guardar_indice_npz.
El comando permite elegir OpenAI o un modelo local de Sentence Transformers.
Ejemplo: python -m ingest.embeddings data/chunks/nubbix_sections.jsonl
"""

import argparse
import math
import os
import re
import tomllib
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from openai import OpenAIError

from src.compartido.rutas import RAIZ
from src.compartido.datos.indice import guardar_indice_npz, siguiente_indice
from src.compartido.datos.archivos_jsonl import cargar_chunks
from src.compartido.datos.embeddings import preparar_generador_embeddings, validar_config_embedding
from src.compartido.errors import ErrorAplicacion


def generar_embeddings(chunks, generar_vectores, modelo, tamano_lote=16):
    """Agrega un vector a cada chunk, sin modificar los chunks originales.

    generar_vectores debe ser una función que reciba una lista de textos y
    devuelva una lista de vectores en el mismo orden. modelo es el nombre del modelo que esa función usa;
    aquí solo se registra, no se selecciona ni se carga ningún modelo.
    """
    if tamano_lote <= 0:
        raise ValueError("El tamaño del lote debe ser mayor que cero.")
    if not modelo.strip():
        raise ValueError("Se debe indicar el nombre del modelo de embeddings.")

    resultado = []
    dimensiones = None
    for inicio in range(0, len(chunks), tamano_lote):
        lote = chunks[inicio:inicio + tamano_lote]
        textos = [chunk["text"] for chunk in lote]

        # Único punto de conexión con el generador de embeddings.
        vectores = generar_vectores(textos)
        if len(vectores) != len(lote):
            raise ValueError("El generador debe devolver exactamente un vector por chunk.")

        for chunk, vector in zip(lote, vectores):
            vector = [float(valor) for valor in vector]
            if not vector or not all(math.isfinite(valor) for valor in vector):
                raise ValueError("Cada embedding debe contener números finitos y no estar vacío.")
            if dimensiones is None:
                dimensiones = len(vector)
            elif len(vector) != dimensiones:
                raise ValueError("Todos los embeddings deben tener la misma cantidad de dimensiones.")

            # Conservamos el ID, el texto, el conteo de tokens y los metadatos.
            resultado.append({
                **chunk,
                "embedding_model": modelo,
                "embedding": vector,
            })
    return resultado


def crear_indice(archivo, proveedor=None, modelo=None, max_seq_length=None, tamano_lote=16, *, metricas=None):
    """Guarda el NPZ y devuelve su ruta; opcionalmente completa métricas."""
    if metricas is None:
        metricas = {}
    raiz = RAIZ
    load_dotenv(raiz / ".env")
    if type(tamano_lote) is not int or not 1 <= tamano_lote <= 32:
        raise ValueError("batch-size debe estar entre 1 y 32.")
    entrada = raiz / Path(archivo)

    # Leemos solo la opción de embeddings, sin cargar el flujo del chatbot.
    with (raiz / "config" / "config.toml").open("rb") as archivo_config:
        configuracion = tomllib.load(archivo_config)
    nombre_proveedor = proveedor or configuracion.get("EMBEDDING_PROVIDER")
    if not isinstance(nombre_proveedor, str) or nombre_proveedor.strip().lower() not in {"openai", "local"}:
        raise ValueError('EMBEDDING_PROVIDER debe ser "openai" o "local" en config/config.toml.')
    nombre_proveedor = nombre_proveedor.strip().lower()
    config_embedding = {"provider": nombre_proveedor}
    if nombre_proveedor == "openai":
        modelo = modelo if modelo is not None else os.getenv("OPENAI_EMBEDDING_MODEL_ID", "text-embedding-3-small")
        if max_seq_length is not None:
            raise ValueError("--max-seq-length solo se usa con --provider local.")
    else:
        modelo = modelo if modelo is not None else os.getenv(
            "LOCAL_EMBEDDING_MODEL_ID", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        max_seq_length = max_seq_length if max_seq_length is not None else configuracion.get("LOCAL_EMBEDDING_MAX_SEQ_LENGTH", 128)
        config_embedding.update({"max_seq_length": max_seq_length, "normalize_embeddings": True})
    modelo = modelo.strip()
    validar_config_embedding(modelo, config_embedding)
    tarifa = None
    if nombre_proveedor == "openai":
        tarifa = next((precio["usd_per_million_tokens"]
                       for precio in configuracion.get("EMBEDDING_PRICES", [])
                       if precio["model"] == modelo), None)
        if tarifa is not None and (
            type(tarifa) not in (int, float) or not math.isfinite(tarifa) or tarifa < 0
        ):
            raise ValueError("La tarifa de embeddings debe ser un número finito mayor o igual a cero.")

    # Cada modelo y ventana local tiene sus propios archivos para comparar.
    nombre_modelo = re.sub(r"[^A-Za-z0-9._-]+", "_", modelo.rsplit("/", 1)[-1])
    nombre_salida = f"{entrada.stem}_{nombre_proveedor}_{nombre_modelo}"
    if nombre_proveedor == "local":
        nombre_salida += f"_len{max_seq_length}"
    salida_npz = siguiente_indice(raiz / "data/indices" / f"{nombre_salida}.npz")

    chunks = cargar_chunks(entrada)
    print(f"Proveedor: {nombre_proveedor} | Modelo: {modelo} | Chunks: {len(chunks)}")
    inicio = perf_counter()
    generar_vectores = preparar_generador_embeddings(
        modelo, config_embedding, [chunk["text"] for chunk in chunks], metricas=metricas,
    )
    segundos_preparacion = perf_counter() - inicio
    posiciones = metricas.pop("posiciones_truncadas")
    metricas["ids_truncados"] = [chunks[i]["id"] for i in posiciones]

    # El tiempo mide la generación, sin incluir la carga/descarga del modelo.
    inicio = perf_counter()
    resultado = generar_embeddings(chunks, generar_vectores, modelo, tamano_lote)
    segundos = perf_counter() - inicio
    for chunk in resultado:
        chunk["embedding_config"] = config_embedding
    print(f"{len(resultado)} vectores de {len(resultado[0]['embedding'])} dimensiones | Generación: {segundos:.2f} s")
    if nombre_proveedor == "local":
        print("Costo por llamada a API: 0 (ejecución local).")
    inicio = perf_counter()
    guardar_indice_npz(resultado, salida_npz)
    segundos_guardado = perf_counter() - inicio
    tokens_api = metricas["tokens_api"]
    costo = 0.0 if nombre_proveedor == "local" else (
        round(tokens_api * tarifa / 1_000_000, 12)
        if tokens_api is not None and tarifa is not None else None
    )
    metricas.update(
        proveedor=nombre_proveedor,
        modelo=modelo,
        configuracion=config_embedding,
        tamano_lote=tamano_lote,
        vectores=len(resultado),
        dimensiones=len(resultado[0]["embedding"]),
        tarifa_usd_por_millon_tokens=tarifa,
        costo_api_usd_estimado=costo,
        # El costo se basa en las respuestas recibidas, no en la factura del proveedor.
        tiempos_segundos={
            "preparacion_modelo": round(segundos_preparacion, 4),
            "generacion_vectores": round(segundos, 4),
            "guardado_npz": round(segundos_guardado, 4),
        },
    )
    return salida_npz


def main():
    """Genera embeddings con el proveedor elegido y guarda solo el NPZ."""
    parser = argparse.ArgumentParser(description="Genera embeddings de un JSONL de chunks con OpenAI o un modelo local.")
    parser.add_argument("archivo", type=Path, help="JSONL creado por el comando de chunking.")
    parser.add_argument("--provider", choices=["openai", "local"], help="Reemplaza EMBEDDING_PROVIDER de config/config.toml para esta ejecución.")
    parser.add_argument("--model", help="Modelo; por defecto se lee la variable del proveedor en .env.")
    parser.add_argument("--max-seq-length", type=int, help="Solo local: ventana de entrada en tokens; por defecto se lee config/config.toml (128).")
    parser.add_argument("--batch-size", type=int, default=16, help="Textos por lote, entre 1 y 32 (default: 16).")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 32:
        parser.error("batch-size debe estar entre 1 y 32.")

    try:
        crear_indice(
            args.archivo, proveedor=args.provider, modelo=args.model,
            max_seq_length=args.max_seq_length, tamano_lote=args.batch_size,
        )
    except (OSError, ValueError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo completar la solicitud ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")


if __name__ == "__main__":
    main()
