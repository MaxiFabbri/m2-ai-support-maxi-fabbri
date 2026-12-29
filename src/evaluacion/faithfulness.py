"""Evalúa el respaldo de una respuesta en los chunks usados para generarla.

El juez recibe contexto y respuesta, sin pregunta ni golden dataset.
No usa caché ni guarda archivos de resultados.
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from dotenv import load_dotenv
from pydantic import ValidationError

from src.compartido.rutas import RAIZ
from src.compartido.config import AppConfig
from src.compartido.datos.archivos_jsonl import cargar_chunks
from src.compartido.errors import ContratoInvalidoError, ErrorAplicacion
from src.compartido.llm.call_handler import CallHandler
from src.rag.generation import preparar_contexto
from src.compartido.llm.prompt_yaml import cargar_prompt_yaml
from src.compartido.llm.router import Router
from src.compartido.schemas import FaithfulnessResponse


def resumir_faithfulness(evaluaciones):
    """Promedia puntajes por respuesta y cuenta los casos excluidos del promedio.

    Las respuestas sin afirmaciones se separan de los errores técnicos o de
    formato. Un puntaje válido de cero sí participa del promedio.
    Los errores del juez de relevancia/correctitud no afectan este resumen.
    """
    if not evaluaciones:
        raise ValueError("No hay respuestas para resumir faithfulness.")
    errores = sum(
        bool(fila.get("error_generacion") or fila.get("error_faithfulness"))
        for fila in evaluaciones
    )
    puntajes = [
        fila["faithfulness"] for fila in evaluaciones
        if not (fila.get("error_generacion") or fila.get("error_faithfulness"))
        and fila["faithfulness"] is not None
    ]
    return {
        "faithfulness": mean(puntajes) if puntajes else None,
        "evaluables": len(puntajes),
        "no_evaluables": len(evaluaciones) - len(puntajes) - errores,
        "errores": errores,
    }


class JuezFaithfulness:
    """Pide afirmaciones al proveedor de M1 y calcula su proporción respaldada."""

    def __init__(self, router, archivo_prompt=None):
        self.router = router
        self.llamadas = CallHandler(router.config)
        raiz = RAIZ
        self.archivo_prompt = raiz / (archivo_prompt or "prompts/faithfulness_v1.yaml")
        datos = cargar_prompt_yaml(
            self.archivo_prompt, requiere_contexto=True,
            requiere_reglas=True, requiere_respuesta=True,
        )
        self.version = datos["version"]
        self.reglas = datos["reglas"]
        self.plantilla = datos["plantilla"]
        self.parameters = datos["parameters"]
        self.segundos = 0.0

    def evaluar(self, chunks, respuesta):
        """Devuelve faithfulness, afirmaciones y motivo si no hay nada evaluable.

        Un contexto vacío también se evalúa: no respalda afirmaciones factuales.
        Los fallos del proveedor y las respuestas inválidas se propagan como errores.
        """
        self.segundos = 0.0
        if not isinstance(respuesta, str) or not respuesta.strip():
            raise ValueError("La respuesta a evaluar debe ser un texto no vacío.")
        # El generador usa esta misma preparación: conserva textos completos e IDs.
        contexto = json.dumps(preparar_contexto(chunks), ensure_ascii=False)
        mensajes = [
            {"role": "system", "content": self.reglas},
            {"role": "user", "content": self.plantilla.format(contexto=contexto, respuesta=respuesta)},
        ]
        inicio = perf_counter()
        try:
            texto = self.llamadas.llamar(lambda: self.router.ask(mensajes, self.parameters))
            try:
                juicio = FaithfulnessResponse.model_validate_json(texto)
            except ValidationError as error:
                raise ContratoInvalidoError(
                    "El juez debe devolver un JSON con afirmaciones, textos no vacíos "
                    "y valores respaldada de tipo booleano, sin campos adicionales."
                ) from error
        finally:
            self.segundos = perf_counter() - inicio

        afirmaciones = juicio.afirmaciones
        total = len(afirmaciones)
        respaldadas = sum(afirmacion.respaldada for afirmacion in afirmaciones)
        return {
            "faithfulness": respaldadas / total if total else None,
            "afirmaciones": [afirmacion.model_dump() for afirmacion in afirmaciones],
            "motivo": None if total else "La respuesta no contiene afirmaciones verificables.",
        }


def main():
    parser = argparse.ArgumentParser(description="Evalúa una respuesta contra su contexto con un LLM como juez.")
    parser.add_argument("respuesta", help="Texto generado que se evaluará.")
    parser.add_argument("archivo", type=Path, help="JSONL de ingesta con exactamente los chunks usados para generar la respuesta; se usan todos.")
    parser.add_argument("--provider", choices=["openai", "gemini", "nvidia"], help="Proveedor del juez; por defecto el primero de LLM_PROVIDERS.")
    parser.add_argument("--prompt", type=Path, default=Path("prompts/faithfulness_v1.yaml"), help="Prompt YAML del juez relativo a la raíz del proyecto.")
    args = parser.parse_args()
    if not args.respuesta.strip():
        parser.error("La respuesta a evaluar no puede estar vacía.")
    raiz = RAIZ

    try:
        chunks = cargar_chunks(raiz / args.archivo)
        load_dotenv(raiz / ".env")
        config = AppConfig(raiz / "config/config.toml")
        router = Router(config, provider=args.provider)
        router.stage = "faithfulness"
        juez = JuezFaithfulness(router, raiz / args.prompt)
        print(f"Proveedor del juez: {router.primary} | Chunks de contexto: {len(chunks)}")
        print(f"Prompt: {juez.archivo_prompt.name} | Versión: {juez.version}")
        resultado = juez.evaluar(chunks, args.respuesta)
        if resultado["faithfulness"] is None:
            print(f"\nFaithfulness: no evaluable. {resultado['motivo']}")
        else:
            print(f"\nFaithfulness: {resultado['faithfulness']:.1%}")
        print(json.dumps(resultado, ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
