"""Reescribe la pregunta y busca con la híbrida, conservando la original.

Ejemplo desde la raíz:
python -m src.buscar_reescritura "como activo la autenticasion de dos fatores?" --collection nubbix_openai_sections --provider openai
"""

import argparse
import json
import os
from pathlib import Path

from src.buscar_hibrida import buscar_hibrida
from src.config import AppConfig
from src.errors import ErrorAplicacion
from src.query_rewriting import QueryRewriter


def main():
    parser = argparse.ArgumentParser(description="Reescribe una pregunta con un prompt YAML y busca en Chroma.")
    parser.add_argument("pregunta", help="Pregunta original entre comillas.")
    parser.add_argument("--collection", required=True, help="Colección que contiene los textos y embeddings.")
    parser.add_argument("--provider", choices=["openai", "gemini", "nvidia"], help="Proveedor de chat; por defecto el primero de LLM_PROVIDERS en config/config.toml.")
    parser.add_argument("--model", help="Modelo de chat; por defecto el MODEL_ID del proveedor en .env.")
    parser.add_argument("--prompt", type=Path, default=Path("config/prompts/query_rewriting_v1.yaml"), help="Prompt YAML, relativo a la raíz del proyecto.")
    parser.add_argument("--k", type=int, default=5, help="Resultados finales (default: 5).")
    parser.add_argument("--candidatos", type=int, default=20, help="Candidatos por buscador, al menos k (default: 20).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if not args.pregunta.strip() or args.k <= 0 or args.candidatos < args.k:
        parser.error("La pregunta debe tener contenido; k debe ser positivo y candidatos debe ser al menos k.")
    if args.model is not None and not args.model.strip():
        parser.error("model debe tener contenido.")
    raiz = Path(__file__).resolve().parents[1]
    directorio = raiz / args.db_path

    try:
        import chromadb
        from chromadb.errors import ChromaError
        from dotenv import load_dotenv
        from openai import OpenAIError
        from src.llm.router import Router
        from src.registros.metrics_log import normalizar_usage
    except ImportError:
        parser.exit(1, "Falta una dependencia de M1. Ejecutá: python -m pip install -r requirements-chatbot.txt\n")

    try:
        if not (directorio / "chroma.sqlite3").is_file():
            raise ValueError(f"No hay una base Chroma en {directorio}. Cargá primero un índice con ingest.cargar_chroma.")
        load_dotenv(raiz / ".env")
        config = AppConfig(raiz / "config/config.toml")
        router = Router(config, provider=args.provider, model_id=args.model)
        router.stage = "query_rewriting"
        reescritor = QueryRewriter(router, raiz / args.prompt)
        cliente = chromadb.PersistentClient(path=str(directorio))
        coleccion = cliente.get_collection(args.collection, embedding_function=None)
        if coleccion.count() == 0:
            raise ValueError("La colección está vacía. Cargá primero un índice NPZ.")
        modelo = args.model or os.getenv(f"{router.primary.upper()}_MODEL_ID", "").strip()
        print(f"Colección: {coleccion.name} | Rewriting: {router.primary} | Modelo de chat: {modelo or '(sin configurar)'}")
        consulta = reescritor.reescribir(args.pregunta)
        print(f"Prompt: {reescritor.archivo_prompt} | Versión: {reescritor.version or 'no disponible'}")
        print(f"\nPregunta original: {args.pregunta}")
        print(f"Consulta para buscar: {consulta}")
        print(f"Tiempo de rewriting: {reescritor.segundos:.2f} s")
        if not reescritor.aplicado:
            print(f"Se usa la pregunta original como fallback: {reescritor.motivo_fallback}")
        uso = normalizar_usage(router.obtener_usage(), router.primary)
        entrada = uso["prompt_tokens"] if uso["prompt_tokens"] is not None else "no informado"
        salida = uso["completion_tokens"] if uso["completion_tokens"] is not None else "no informado"
        print(f"Tokens del último intento de chat: entrada={entrada} | salida={salida}")

        # Solo la consulta elegida se usa para recuperar chunks. Conservamos
        # la pregunta original aparte para un futuro re-ranking o respuesta.
        resultados = buscar_hibrida(consulta, coleccion, k=args.k, candidatos=args.candidatos)
        print(f"\nChunks recuperados: {len(resultados)}")
        for posicion, chunk in enumerate(resultados, start=1):
            print(f"\n{'=' * 60}\n{posicion}. {chunk['id']} | Puntaje RRF: {chunk['puntaje_rrf']:.6f}")
            print(f"\nTexto:\n{chunk['texto']}")
            print("\nMetadatos:")
            print(json.dumps(chunk["metadatos"], ensure_ascii=False, indent=2))
    except ImportError:
        parser.exit(1, "Revisá requirements-chatbot.txt y, si la colección usa embeddings locales, requirements-local.txt.\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar el embedding de la consulta ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
