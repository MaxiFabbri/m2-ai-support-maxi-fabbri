"""Juez de relevancia y correctitud sobre pregunta, respuesta y referencia.

Reutiliza los proveedores de M1. No busca en Chroma, no usa caché y no guarda
resultados. La referencia viene del golden o se entrega como texto explícito.
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from dotenv import load_dotenv
from pydantic import ValidationError

from src.config import AppConfig
from src.errors import ContratoInvalidoError, ErrorAplicacion
from src.evaluacion.metricas_retrieval import validar_evidencia
from src.llm.call_handler import CallHandler
from src.llm.prompt_yaml import cargar_prompt_yaml
from src.llm.router import Router
from src.schemas import RelevanciaCorrectitudResponse


def preparar_referencia(evidencia):
    """Representa las evidencias del golden sin perder sus alternativas."""
    validar_evidencia(evidencia)
    grupos = [
        {"grupo": numero, "alternativas": alternativas}
        for numero, alternativas in enumerate(evidencia, start=1)
    ]
    return json.dumps(grupos, ensure_ascii=False)


def resumir_relevancia_correctitud(evaluaciones):
    """Promedia ambos puntajes sobre casos válidos, sin depender de faithfulness."""
    if not evaluaciones:
        raise ValueError("No hay respuestas para resumir relevancia y correctitud.")
    validas = [
        fila for fila in evaluaciones
        if not (fila.get("error_generacion") or fila.get("error_relevancia_correctitud"))
        and fila["relevancia"] is not None and fila["correctitud"] is not None
    ]
    return {
        "relevancia": mean(fila["relevancia"] for fila in validas) if validas else None,
        "correctitud": mean(fila["correctitud"] for fila in validas) if validas else None,
        "evaluables": len(validas),
        "errores": len(evaluaciones) - len(validas),
    }


class JuezRelevanciaCorrectitud:
    """Evalúa dos indicadores independientes en escala de 1 a 5."""

    def __init__(self, router, archivo_prompt=None):
        self.router = router
        self.llamadas = CallHandler(router.config)
        raiz = Path(__file__).resolve().parents[2]
        self.archivo_prompt = raiz / (archivo_prompt or "config/prompts/relevancia_correctitud_v1.yaml")
        datos = cargar_prompt_yaml(
            self.archivo_prompt, requiere_reglas=True,
            campos_requeridos=("consulta", "respuesta", "referencia"),
        )
        self.version = datos["version"]
        self.reglas = datos["reglas"]
        self.plantilla = datos["plantilla"]
        self.parameters = datos["parameters"]
        self.segundos = 0.0

    def evaluar(self, pregunta, respuesta, referencia):
        """Devuelve relevancia y correctitud; propaga errores de proveedor o formato."""
        self.segundos = 0.0
        for nombre, valor in (("pregunta", pregunta), ("respuesta", respuesta), ("referencia", referencia)):
            if not isinstance(valor, str) or not valor.strip():
                raise ValueError(f"El campo {nombre} debe ser un texto no vacío.")
        mensajes = [
            {"role": "system", "content": self.reglas},
            {"role": "user", "content": self.plantilla.format(
                consulta=pregunta, respuesta=respuesta, referencia=referencia,
            )},
        ]
        inicio = perf_counter()
        try:
            texto = self.llamadas.llamar(lambda: self.router.ask(mensajes, self.parameters))
            try:
                juicio = RelevanciaCorrectitudResponse.model_validate_json(texto)
            except ValidationError as error:
                raise ContratoInvalidoError(
                    "El juez debe devolver únicamente relevancia y correctitud "
                    "como enteros entre 1 y 5."
                ) from error
        finally:
            self.segundos = perf_counter() - inicio
        return juicio.model_dump()


def main():
    parser = argparse.ArgumentParser(description="Evalúa relevancia y correctitud con un LLM como juez.")
    parser.add_argument("pregunta", help="Pregunta original del usuario.")
    parser.add_argument("respuesta", help="Respuesta generada que se evaluará.")
    parser.add_argument("referencia", help="Texto de referencia esperado para responder la pregunta.")
    parser.add_argument("--provider", choices=["openai", "gemini", "nvidia"], help="Proveedor del juez; por defecto el primero de LLM_PROVIDERS.")
    parser.add_argument("--prompt", type=Path, default=Path("config/prompts/relevancia_correctitud_v1.yaml"), help="Prompt YAML relativo a la raíz del proyecto.")
    args = parser.parse_args()
    if any(not valor.strip() for valor in (args.pregunta, args.respuesta, args.referencia)):
        parser.error("La pregunta, la respuesta y la referencia deben tener contenido.")
    raiz = Path(__file__).resolve().parents[2]

    try:
        load_dotenv(raiz / ".env")
        config = AppConfig(raiz / "config/config.toml")
        router = Router(config, provider=args.provider)
        router.stage = "relevancia_correctitud"
        juez = JuezRelevanciaCorrectitud(router, raiz / args.prompt)
        print(f"Proveedor del juez: {router.primary}")
        print(f"Prompt: {juez.archivo_prompt.name} | Versión: {juez.version}")
        resultado = juez.evaluar(args.pregunta, args.respuesta, args.referencia)
        print(f"\nRelevancia: {resultado['relevancia']}/5 | Correctitud: {resultado['correctitud']}/5")
    except (OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
