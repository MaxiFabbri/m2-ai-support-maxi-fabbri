"""Etapa de embeddings, independiente del chunking y de cualquier proveedor.

Flujo: cargar_chunks -> generar_embeddings -> guardar JSONL y NPZ.
El comando usa OpenAIProvider.embed; el procesamiento sigue separado del proveedor.
Ejemplo: python -m ingest.embeddings data/chunks/nubbix_sections.jsonl
"""

import json
import math
import argparse
import os
import tomllib
from pathlib import Path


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
    """Genera embeddings con OpenAI una vez y los guarda en JSONL y NPZ."""
    from dotenv import load_dotenv
    from openai import OpenAIError
    from src.errors import ErrorAplicacion
    from src.llm.providers.openai_provider import OpenAIProvider
    from ingest.indice import guardar_indice_npz

    raiz = Path(__file__).resolve().parents[1]
    load_dotenv(raiz / ".env")
    parser = argparse.ArgumentParser(description="Genera embeddings de un JSONL de chunks con OpenAI.")
    parser.add_argument("archivo", type=Path, help="JSONL creado por el comando de chunking.")
    parser.add_argument("--output", type=Path, help="Destino JSONL; por defecto data/embeddings/<nombre>.jsonl. El NPZ se guarda en data/indices/ con el mismo nombre base.")
    parser.add_argument("--model", choices=["text-embedding-3-small", "text-embedding-3-large"],
                        default=os.getenv("OPENAI_EMBEDDING_MODEL_ID", "text-embedding-3-small").strip())
    parser.add_argument("--batch-size", type=int, default=16, help="Textos por llamada, entre 1 y 32 (default: 16).")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 32:
        parser.error("batch-size debe estar entre 1 y 32.")
    if args.model not in {"text-embedding-3-small", "text-embedding-3-large"}:
        parser.error("OPENAI_EMBEDDING_MODEL_ID debe ser text-embedding-3-small o text-embedding-3-large.")

    entrada = raiz / args.archivo
    salida = raiz / args.output if args.output else raiz / "data/embeddings" / entrada.name
    salida_npz = raiz / "data/indices" / f"{salida.stem}.npz"
    if salida.suffix.lower() != ".jsonl":
        parser.error("El archivo de salida de --output debe tener extensión .jsonl.")
    if entrada.resolve() == salida.resolve():
        parser.error("La salida debe ser distinta del JSONL original de chunks.")

    try:
        # Leemos solo la opción de embeddings, sin cargar el flujo del chatbot.
        with (raiz / "config" / "config.toml").open("rb") as archivo_config:
            configuracion = tomllib.load(archivo_config)
        nombre_proveedor = configuracion.get("EMBEDDING_PROVIDER")
        if not isinstance(nombre_proveedor, str) or nombre_proveedor.strip().lower() != "openai":
            raise ValueError('Configurá EMBEDDING_PROVIDER = "openai" en config/config.toml. Es el único proveedor de embeddings admitido.')
        nombre_proveedor = nombre_proveedor.strip().lower()

        chunks = cargar_chunks(entrada)
        # Ambos modelos admitidos usan cl100k_base, igual que el chunking.
        import tiktoken

        codificador = tiktoken.get_encoding("cl100k_base")
        for chunk in chunks:
            if len(codificador.encode(chunk["text"], disallowed_special=())) > 8192:
                raise ValueError("Un chunk supera 8192 tokens. Hay que dividirlo antes de generar embeddings.")
        proveedor = OpenAIProvider()

        def generar_vectores(textos):
            return proveedor.embed(textos, args.model)

        print(f"Proveedor: {nombre_proveedor} | Modelo: {args.model} | Chunks: {len(chunks)}")
        resultado = generar_embeddings(chunks, generar_vectores, args.model, args.batch_size)
        # Ambos archivos usan el mismo resultado: no se vuelve a llamar a la API.
        guardar_embeddings(resultado, salida)
        print(f"Embeddings guardados: {salida}")
        guardar_indice_npz(resultado, salida_npz)
    except (OSError, ValueError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo completar la solicitud ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")


if __name__ == "__main__":
    main()
