"""Genera variantes con un YAML versionado y busca con multiquery + RRF.

Ejemplo desde la raíz:
python -m src.buscar_multiquery "¿Cómo pido acceso a AWS y rindo los gastos de un curso?" --collection nubbix_openai_sections --provider openai
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import chromadb
from chromadb.errors import ChromaError
from dotenv import load_dotenv
from openai import OpenAIError

from src.config import AppConfig
from src.errors import ErrorAplicacion
from src.llm.router import Router
from src.multiquery import MultiQueryGenerator, buscar_multiquery
from src.registros.metrics_log import normalizar_usage


def main():
    parser = argparse.ArgumentParser(description="Busca con la pregunta original y variantes generadas por un modelo de chat.")
    parser.add_argument("pregunta", help="Pregunta original entre comillas.")
    parser.add_argument("--collection", required=True, help="Colección que contiene los textos y embeddings.")
    parser.add_argument("--provider", choices=["openai", "gemini", "nvidia"], help="Proveedor de chat; por defecto el primero de LLM_PROVIDERS en config/config.toml.")
    parser.add_argument("--model", help="Modelo de chat; por defecto el MODEL_ID del proveedor en .env.")
    parser.add_argument("--prompt", type=Path, default=Path("config/prompts/multiquery_v1.yaml"), help="Prompt YAML, relativo a la raíz del proyecto.")
    parser.add_argument("--k", type=int, default=5, help="Resultados finales (default: 5).")
    parser.add_argument("--candidatos", type=int, default=20, help="Candidatos por buscador y consulta, al menos k (default: 20).")
    parser.add_argument("--rrf-constant", type=int, default=60, help="Constante de las fusiones RRF, desde 1 (default: 60).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if not args.pregunta.strip() or args.k <= 0 or args.candidatos < args.k or args.rrf_constant < 1:
        parser.error("La pregunta debe tener contenido; k debe ser positivo; candidatos debe ser al menos k y rrf-constant al menos 1.")
    if args.model is not None and not args.model.strip():
        parser.error("model debe tener contenido.")
    raiz = Path(__file__).resolve().parents[1]
    directorio = raiz / args.db_path

    try:
        if not (directorio / "chroma.sqlite3").is_file():
            raise ValueError(f"No hay una base Chroma en {directorio}. Cargá primero un índice con ingest.cargar_chroma.")
        load_dotenv(raiz / ".env")
        config = AppConfig(raiz / "config/config.toml")
        router = Router(config, provider=args.provider, model_id=args.model)
        router.stage = "multiquery"
        generador = MultiQueryGenerator(router, raiz / args.prompt)
        cliente = chromadb.PersistentClient(path=str(directorio))
        coleccion = cliente.get_collection(args.collection, embedding_function=None)
        if coleccion.count() == 0:
            raise ValueError("La colección está vacía. Cargá primero un índice NPZ.")
        modelo = args.model or os.getenv(f"{router.primary.upper()}_MODEL_ID", "").strip()
        print(f"Colección: {coleccion.name} | Multiquery: {router.primary} | Modelo de chat: {modelo or '(sin configurar)'}")
        consultas = generador.generar_consultas(args.pregunta)
        print(f"\nConsultas generadas: {consultas}")
        print(f"Prompt: {generador.archivo_prompt} | Versión: {generador.version or 'no disponible'}")
        print(f"Tiempo de generación de variantes: {generador.segundos:.2f} s")
        if not generador.aplicado:
            print(f"Se busca solo con la pregunta original: {generador.motivo_fallback}")
        print("\nConsultas para buscar:")
        for numero, texto in enumerate(consultas, start=1):
            origen = "original" if numero == 1 else "variante"
            print(f"{numero}. ({origen}) {texto}")
        uso = normalizar_usage(router.obtener_usage(), router.primary)
        entrada = uso["prompt_tokens"] if uso["prompt_tokens"] is not None else "no informado"
        salida = uso["completion_tokens"] if uso["completion_tokens"] is not None else "no informado"
        print(f"Tokens del último intento de chat: entrada={entrada} | salida={salida}")

        inicio = perf_counter()
        resultados = buscar_multiquery(
            consultas, coleccion, k=args.k, candidatos=args.candidatos, constante=args.rrf_constant,
        )
        print(f"\nTiempo de búsqueda multiquery: {perf_counter() - inicio:.2f} s | Chunks recuperados: {len(resultados)}")
        print("Las posiciones corresponden a las consultas numeradas arriba; — indica que el chunk no apareció entre sus candidatos.")
        for posicion, chunk in enumerate(resultados, start=1):
            print(f"\n{'=' * 60}\n{posicion}. {chunk['id']} | Puntaje RRF multiquery: {chunk['puntaje_rrf_multiquery']:.6f}")
            origenes = " | ".join(f"Consulta {numero}: {puesto or '—'}" for numero, puesto in enumerate(chunk["posiciones_consultas"], start=1))
            print(origenes)
            print(f"\nTexto:\n{chunk['texto']}")
            print("\nMetadatos:")
            print(json.dumps(chunk["metadatos"], ensure_ascii=False, indent=2))
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar los embeddings de las consultas ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
