"""Busca candidatos híbridos y los reordena con un proveedor de chat de M1.

Ejemplo desde la raíz:
python -m src.buscar_reranking_llm "¿Cómo activo MFA?" --collection nubbix_openai_sections --provider openai
"""

import argparse
import json
import os
from pathlib import Path

from src.buscar_hibrida import buscar_hibrida
from src.config import AppConfig
from src.errors import ErrorAplicacion
from src.reranking_llm import ReRankerLLM


def main():
    parser = argparse.ArgumentParser(description="Re-ranking con un modelo de chat y un prompt YAML seleccionable.")
    parser.add_argument("pregunta", help="Pregunta entre comillas.")
    parser.add_argument("--collection", required=True, help="Colección que contiene los textos y embeddings.")
    parser.add_argument("--provider", choices=["openai", "gemini", "nvidia"], help="Proveedor de chat; por defecto el primero de LLM_PROVIDERS en config/config.toml.")
    parser.add_argument("--model", help="Modelo de chat; por defecto el MODEL_ID del proveedor en .env.")
    parser.add_argument("--prompt", type=Path, default=Path("config/prompts/reranking_llm_v1.yaml"), help="Prompt YAML, relativo a la raíz del proyecto.")
    parser.add_argument("--k", type=int, default=5, help="Resultados finales (default: 5).")
    parser.add_argument("--candidatos", type=int, default=20, help="Candidatos híbridos a reordenar, al menos k (default: 20).")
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
        router.stage = "reranking"
        reordenador = ReRankerLLM(router, raiz / args.prompt)
        cliente = chromadb.PersistentClient(path=str(directorio))
        coleccion = cliente.get_collection(args.collection, embedding_function=None)
        modelo = args.model or os.getenv(f"{router.primary.upper()}_MODEL_ID", "").strip()
        print(f"Colección: {coleccion.name} | Pregunta: {args.pregunta}")
        print(f"Re-ranking: {router.primary} | Modelo de chat: {modelo or '(sin configurar)'}")
        print(f"Prompt: {reordenador.archivo_prompt} | Versión: {reordenador.version}")
        candidatos = buscar_hibrida(
            args.pregunta, coleccion, k=args.candidatos, candidatos=args.candidatos,
        )
        resultados = reordenador.reordenar(args.pregunta, candidatos, k=args.k)
        if not resultados:
            print("No hay candidatos para mostrar.")
            return
        print(f"\nTiempo de re-ranking: {reordenador.segundos:.2f} s | Candidatos: {len(candidatos)}")
        if not reordenador.aplicado:
            print(f"Se conserva el orden híbrido: {reordenador.motivo_fallback}")

        ancho = max(22, max(len(chunk["id"]) for chunk in candidatos))
        print(f"\n{'Pos.':<5} {'Híbrida':<{ancho}} {'Resultado':<{ancho}} {'Origen':>7} {'Puntaje':>10}")
        for posicion, (antes, despues) in enumerate(zip(candidatos, resultados), start=1):
            puntaje = f"{despues['puntaje_rerank']:.2f}" if despues["puntaje_rerank"] is not None else "—"
            print(f"{posicion:<5} {antes['id']:<{ancho}} {despues['id']:<{ancho}} {despues['posicion_original']:>7} {puntaje:>10}")
        print("Origen indica la posición en la lista híbrida completa; mayor puntaje significa mayor relevancia evaluada.")
        uso = normalizar_usage(router.obtener_usage(), router.primary)
        entrada = uso["prompt_tokens"] if uso["prompt_tokens"] is not None else "no informado"
        salida = uso["completion_tokens"] if uso["completion_tokens"] is not None else "no informado"
        print(f"Tokens del último intento de chat: entrada={entrada} | salida={salida}")

        for posicion, chunk in enumerate(resultados, start=1):
            print(f"\n{'=' * 60}\n{posicion}. {chunk['id']} | Posición original: {chunk['posicion_original']}")
            print(f"\nTexto:\n{chunk['texto']}")
            print("\nMetadatos:")
            print(json.dumps(chunk["metadatos"], ensure_ascii=False, indent=2))
    except ImportError:
        parser.exit(1, "Revisá requirements-chatbot.txt y, si la colección usa embeddings locales, requirements-local.txt.\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar el embedding de la pregunta ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
