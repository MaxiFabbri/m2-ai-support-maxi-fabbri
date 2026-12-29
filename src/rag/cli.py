import argparse
import json
import sys
from pathlib import Path

from src.compartido.errors import ErrorAplicacion


class SupportCLI:
    """Recibe argumentos y muestra los resultados en la terminal."""

    def __init__(self):
        self.parser = argparse.ArgumentParser(
            description="Recibe una consulta de soporte para Nubbix."
        )
        self.parser.add_argument("consulta", help="Consulta de soporte entre comillas.")
        self.parser.add_argument(
            "--prompt", type=Path,
            help="YAML relativo a config/; por defecto PROMPT_FILE de config/config.toml.",
        )
        self.parser.add_argument(
            "--solo-moderacion", action="store_true",
            help="Ejecutar los controles e imprimir la moderación sin consultar al asistente.",
        )

    def read_arguments(self):
        return self.parser.parse_args()

    def show_response(self, answer: str, usage) -> None:
        if usage is None:
            print("null", file=sys.stderr)
        print(answer)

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
