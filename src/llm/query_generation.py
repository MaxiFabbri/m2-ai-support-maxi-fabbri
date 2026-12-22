"""Flujo compartido de generación para query rewriting y multiquery."""

from time import perf_counter

from pydantic import ValidationError

from src.errors import ErrorAplicacion
from src.llm.call_handler import CallHandler
from src.llm.prompt_builder import PromptBuilder


def generar_consulta_validada(pregunta, router, archivo_prompt, esquema, *, mensaje_contrato):
    """Prepara el YAML, llama al modelo y valida su JSON con el esquema recibido.

    Devuelve la respuesta validada o None, junto con la versión del prompt,
    el motivo del fallo y el tiempo. Cada técnica decide su propio fallback.
    """
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise ValueError("La pregunta no puede estar vacía.")

    respuesta = None
    version = None
    motivo_fallback = None
    inicio = perf_counter()
    try:
        builder = PromptBuilder(pregunta, archivo_prompt)
        if not isinstance(builder.version, str) or not builder.version.strip():
            raise ValueError("El prompt debe indicar version como texto no vacío.")
        version = builder.version
        mensajes = builder.build_messages()
        llamadas = CallHandler(router.config)
        texto = llamadas.llamar(lambda: router.ask(mensajes, builder.parameters))
        # La validación queda fuera del reintento de transporte: una salida
        # inválida permite que la técnica use inmediatamente su fallback.
        respuesta = esquema.model_validate_json(texto)
    except ValidationError:
        # El mensaje describe el contrato sin mostrar la respuesta del modelo.
        motivo_fallback = mensaje_contrato
    except (ErrorAplicacion, OSError, ValueError, TypeError) as error:
        motivo_fallback = str(error)

    return {
        "respuesta": respuesta,
        "version": version,
        "motivo_fallback": motivo_fallback,
        "segundos": perf_counter() - inicio,
    }
