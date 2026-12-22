"""Reescribe una consulta con M1 y conserva la original como fallback."""

from pathlib import Path
from time import perf_counter

from src.errors import ErrorAplicacion


class QueryRewriter:
    def __init__(self, router, archivo_prompt):
        from src.llm.call_handler import CallHandler

        self.router = router
        self.llamadas = CallHandler(router.config)
        self.archivo_prompt = Path(archivo_prompt)
        self.version = None
        self.aplicado = False
        self.motivo_fallback = None
        self.segundos = 0.0

    def reescribir(self, pregunta):
        """Devuelve el texto para buscar; la pregunta original no se modifica."""
        from pydantic import ValidationError
        from src.llm.prompt_builder import PromptBuilder
        from src.schemas import QueryRewritingResponse

        self.version = None
        self.aplicado = False
        self.motivo_fallback = None
        self.segundos = 0.0
        if not isinstance(pregunta, str) or not pregunta.strip():
            raise ValueError("La pregunta no puede estar vacía.")

        inicio = perf_counter()
        try:
            # Reutiliza la lectura y validación del YAML de M1. No pasamos
            # contexto del corpus: reescribir no requiere conocer las respuestas.
            builder = PromptBuilder(pregunta, self.archivo_prompt)
            if not isinstance(builder.version, str) or not builder.version.strip():
                raise ValueError("El prompt debe indicar version como texto no vacío.")
            self.version = builder.version
            mensajes = builder.build_messages()
            respuesta = self.llamadas.llamar(lambda: self.router.ask(mensajes, builder.parameters))
            # Pydantic valida el JSON y el contrato; también quita espacios
            # exteriores antes de exigir al menos un carácter en consulta.
            reescritura = QueryRewritingResponse.model_validate_json(respuesta)
            self.aplicado = True
            return reescritura.consulta
        except ValidationError:
            # No mostramos la respuesta del modelo dentro del mensaje de error.
            self.motivo_fallback = "La respuesta no cumple el contrato: JSON con una consulta de texto no vacía y sin campos adicionales."
            return pregunta
        except (ErrorAplicacion, OSError, ValueError, TypeError) as error:
            # Una llamada fallida o una salida inválida no cambia la consulta.
            self.motivo_fallback = str(error)
            return pregunta
        finally:
            self.segundos = perf_counter() - inicio
