import argparse
import json
import sys
from pathlib import Path

from src.compartido.errors import ErrorAplicacion


class RAGCLI:
    """Recibe opciones de RAG y muestra una sola respuesta JSON por consulta."""

    def __init__(self):
        self.parser = argparse.ArgumentParser(
            description="Busca en la base de Nubbix y genera una respuesta JSON con citas."
        )
        self.parser.add_argument("consulta", help="Consulta de soporte entre comillas.")
        self.parser.add_argument(
            "--prompt", type=Path,
            help="YAML relativo a la raíz; por defecto RAG.PROMPT_FILE de config/config.toml.",
        )
        self.parser.add_argument("--buscador", choices=["hibrida", "vectorial", "bm25"], help="Reemplaza RAG.BUSCADOR para esta consulta.")
        self.parser.add_argument("--collection", help="Reemplaza RAG.COLECCION; determina los embeddings que se usan.")
        self.parser.add_argument("--k", type=int, help="Chunks finales; por defecto RAG.TOP_K.")
        self.parser.add_argument("--candidatos", type=int, help="Candidatos por buscador para la híbrida; por defecto RAG.CANDIDATOS.")
        self.parser.add_argument("--rrf-constant", type=int, help="Constante RRF; por defecto RAG.RRF_CONSTANT.")
        self.parser.add_argument("--provider", choices=["openai", "gemini", "nvidia"], help="Proveedor de chat; por defecto RAG.PROVIDER o LLM_PROVIDERS.")
        self.parser.add_argument("--model", help="Modelo de chat; por defecto RAG.MODEL o el MODEL_ID de .env.")
        self.parser.add_argument("--db-path", type=Path, help="Base Chroma relativa a la raíz; por defecto RAG.DB_PATH.")
        self.parser.add_argument(
            "--solo-moderacion", action="store_true",
            help="Ejecutar solamente los controles de entrada, sin buscar ni generar una respuesta.",
        )

    def read_arguments(self):
        args = self.parser.parse_args()
        if not args.consulta.strip():
            self.parser.error("La consulta no puede estar vacía.")
        if args.model is not None and not args.model.strip():
            self.parser.error("model debe tener contenido.")
        return args

    def show_response(self, respuesta: dict) -> None:
        print(json.dumps(respuesta, ensure_ascii=False, allow_nan=False, indent=2))

    def show_error(self, error: Exception, detail: str | None = None) -> None:
        """Muestra un error tipado como JSON y termina la ejecución con código 2."""
        status_code = error.status_code if isinstance(error, ErrorAplicacion) else 500
        response = {
            "error": {
                "type": type(error).__name__,
                "detail": str(error) if detail is None else detail,
                "status_code": status_code,
            }
        }
        print(json.dumps(response, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
