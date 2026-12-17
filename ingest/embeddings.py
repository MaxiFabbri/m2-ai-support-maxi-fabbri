"""Etapa de embeddings, independiente del chunking y de cualquier proveedor.

Flujo: cargar_chunks -> generar_embeddings -> guardar JSONL y NPZ.
El comando permite elegir OpenAI o un modelo local de Sentence Transformers.
Ejemplo: python -m ingest.embeddings data/chunks/nubbix_sections.jsonl
"""

import json
import math
import argparse
import os
import re
import tomllib
from pathlib import Path
from time import perf_counter


def cargar_chunks(archivo):
    """Lee el JSONL que produjo el chunking y conserva su orden."""
    chunks = []
    with Path(archivo).open(encoding="utf-8-sig") as entrada:
        for numero, linea in enumerate(entrada, start=1):
            if not linea.strip():
                continue
            try:
                chunk = json.loads(linea)
            except json.JSONDecodeError as error:
                raise ValueError(f"JSON inválido en la línea {numero}.") from error
            if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise ValueError(f"El chunk de la línea {numero} debe tener un campo text con contenido.")
            chunks.append(chunk)
    if not chunks:
        raise ValueError("El archivo no contiene chunks.")
    return chunks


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


def guardar_embeddings(chunks_con_embeddings, archivo):
    """Guarda un JSONL separado, por ejemplo en data/embeddings/."""
    destino = Path(archivo)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as salida:
        for chunk in chunks_con_embeddings:
            salida.write(json.dumps(chunk, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    """Genera embeddings con el proveedor elegido y guarda JSONL y NPZ."""
    from dotenv import load_dotenv
    from openai import OpenAIError
    from src.errors import ErrorAplicacion
    from ingest.indice import guardar_indice_npz

    raiz = Path(__file__).resolve().parents[1]
    load_dotenv(raiz / ".env")
    parser = argparse.ArgumentParser(description="Genera embeddings de un JSONL de chunks con OpenAI o un modelo local.")
    parser.add_argument("archivo", type=Path, help="JSONL creado por el comando de chunking.")
    parser.add_argument("--output", type=Path, help="Destino JSONL; por defecto incluye corpus, proveedor y modelo en data/embeddings/. El NPZ usa el mismo nombre en data/indices/.")
    parser.add_argument("--provider", choices=["openai", "local"], help="Reemplaza EMBEDDING_PROVIDER de config/config.toml para esta ejecución.")
    parser.add_argument("--model", help="Modelo; por defecto se lee la variable del proveedor en .env.")
    parser.add_argument("--max-seq-length", type=int, help="Solo local: ventana de entrada en tokens; por defecto se lee config/config.toml (128).")
    parser.add_argument("--batch-size", type=int, default=16, help="Textos por lote, entre 1 y 32 (default: 16).")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 32:
        parser.error("batch-size debe estar entre 1 y 32.")
    entrada = raiz / args.archivo

    try:
        # Leemos solo la opción de embeddings, sin cargar el flujo del chatbot.
        with (raiz / "config" / "config.toml").open("rb") as archivo_config:
            configuracion = tomllib.load(archivo_config)
        nombre_proveedor = args.provider or configuracion.get("EMBEDDING_PROVIDER")
        if not isinstance(nombre_proveedor, str) or nombre_proveedor.strip().lower() not in {"openai", "local"}:
            raise ValueError('EMBEDDING_PROVIDER debe ser "openai" o "local" en config/config.toml.')
        nombre_proveedor = nombre_proveedor.strip().lower()
        if nombre_proveedor == "openai":
            modelo = args.model if args.model is not None else os.getenv("OPENAI_EMBEDDING_MODEL_ID", "text-embedding-3-small")
            modelo = modelo.strip()
            if modelo not in {"text-embedding-3-small", "text-embedding-3-large"}:
                raise ValueError("El modelo de OpenAI debe ser text-embedding-3-small o text-embedding-3-large.")
            if args.max_seq_length is not None:
                raise ValueError("--max-seq-length solo se usa con --provider local.")
        else:
            modelo = args.model if args.model is not None else os.getenv(
                "LOCAL_EMBEDDING_MODEL_ID", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            )
            modelo = modelo.strip()
            if not modelo:
                raise ValueError("Indicá un modelo local con --model o LOCAL_EMBEDDING_MODEL_ID.")
            max_seq_length = args.max_seq_length if args.max_seq_length is not None else configuracion.get("LOCAL_EMBEDDING_MAX_SEQ_LENGTH", 128)
            if type(max_seq_length) is not int or max_seq_length <= 0:
                raise ValueError("La ventana local debe ser un número entero mayor que cero.")

        # Cada modelo y ventana local tiene sus propios archivos para comparar.
        nombre_modelo = re.sub(r"[^A-Za-z0-9._-]+", "_", modelo.rsplit("/", 1)[-1])
        nombre_salida = f"{entrada.stem}_{nombre_proveedor}_{nombre_modelo}"
        if nombre_proveedor == "local":
            nombre_salida += f"_len{max_seq_length}"
        salida = raiz / args.output if args.output else raiz / "data/embeddings" / f"{nombre_salida}.jsonl"
        salida_npz = raiz / "data/indices" / f"{salida.stem}.npz"
        if salida.suffix.lower() != ".jsonl":
            raise ValueError("El archivo de salida de --output debe tener extensión .jsonl.")
        if entrada.resolve() == salida.resolve():
            raise ValueError("La salida debe ser distinta del JSONL original de chunks.")

        chunks = cargar_chunks(entrada)
        config_embedding = {"provider": nombre_proveedor}
        print(f"Proveedor: {nombre_proveedor} | Modelo: {modelo} | Chunks: {len(chunks)}")
        if nombre_proveedor == "openai":
            import tiktoken
            from src.llm.providers.openai_provider import OpenAIProvider

            # Estos modelos usan cl100k_base, igual que el chunking.
            codificador = tiktoken.get_encoding("cl100k_base")
            for chunk in chunks:
                if len(codificador.encode(chunk["text"], disallowed_special=())) > 8192:
                    raise ValueError("Un chunk supera 8192 tokens. Hay que dividirlo antes de generar embeddings.")
            proveedor = OpenAIProvider()

            def generar_vectores(textos):
                return proveedor.embed(textos, modelo)
        else:
            from src.llm.providers.local_provider import LocalProvider

            print("Cargando modelo local en CPU (la primera vez se descarga).")
            proveedor = LocalProvider(modelo, max_seq_length)
            # token_count del chunk usa tiktoken; aquí usamos el tokenizer local.
            largos = proveedor.contar_tokens([chunk["text"] for chunk in chunks])
            cortados = sum(largo > max_seq_length for largo in largos)
            print(f"Ventana: {max_seq_length} tokens | Chunks que se truncarán: {cortados}/{len(chunks)}")
            print("El JSONL y el NPZ conservan el texto completo, aunque el vector represente solo el inicio si se trunca.")
            config_embedding.update({"max_seq_length": max_seq_length, "normalize_embeddings": True})
            generar_vectores = proveedor.embed

        # El tiempo mide la generación, sin incluir la carga/descarga del modelo.
        inicio = perf_counter()
        resultado = generar_embeddings(chunks, generar_vectores, modelo, args.batch_size)
        segundos = perf_counter() - inicio
        for chunk in resultado:
            chunk["embedding_config"] = config_embedding
        print(f"{len(resultado)} vectores de {len(resultado[0]['embedding'])} dimensiones | Generación: {segundos:.2f} s")
        if nombre_proveedor == "local":
            print("Costo por llamada a API: 0 (ejecución local).")
        # Ambos archivos usan el mismo resultado: los vectores se generan una vez.
        guardar_embeddings(resultado, salida)
        print(f"Embeddings guardados: {salida}")
        guardar_indice_npz(resultado, salida_npz)
    except (OSError, ValueError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo completar la solicitud ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except ImportError as error:
        parser.exit(1, f"Falta una dependencia ({error.name}). Para el proveedor local: pip install -r requirements-local.txt\n")


if __name__ == "__main__":
    main()
