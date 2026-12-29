from collections.abc import Callable
from typing import TypeVar
from time import sleep

from pydantic import BaseModel, ValidationError

from src.compartido.errors import ContratoInvalidoError, RespuestaVaciaError, SolicitudFallidaError
from src.compartido.config import validate_retry_delays
from src.compartido.llm.retry import is_transient_error, jitter


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


class ResponseValidator:
    """Valida respuestas y gestiona los intentos ante errores de contrato."""

    def __init__(self, max_intentos: int = 3, retry_base_seconds: float = 1, retry_max_seconds: float = 8):
        if type(max_intentos) is not int or max_intentos < 1:
            raise ValueError("max_intentos debe ser un entero mayor que cero.")
        self.max_intentos = max_intentos
        validate_retry_delays(retry_base_seconds, retry_max_seconds)
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds

    @staticmethod
    def validate(data: str | dict, schema: type[ResponseModel]) -> ResponseModel:
        if isinstance(data, str):
            return schema.model_validate_json(data)
        return schema.model_validate(data)

    def request_and_validate(
        self,
        request: Callable[[list[dict[str, str]]], str | dict],
        messages: list[dict[str, str]],
        schema: type[ResponseModel],
        call_handler=None,
    ) -> ResponseModel:
        """Reconsulta al mismo modelo agregando los errores de Pydantic."""
        errores_previos = ""
        mensajes_actuales = messages.copy()

        # Un único límite incluye llamadas fallidas y respuestas inválidas.
        for intento in range(1, self.max_intentos + 1):
            try:
                answer = request(mensajes_actuales)
            except Exception as error:
                if call_handler is None:
                    if not is_transient_error(error):
                        raise
                    if intento == self.max_intentos:
                        detail = str(error) if isinstance(error, RespuestaVaciaError) else "El proveedor no estuvo disponible."
                        raise SolicitudFallidaError(f"Se agotaron los {self.max_intentos} intentos. {detail}") from error
                else:
                    # Un ValidationError del SDK no es la validación de nuestra respuesta.
                    if isinstance(error, ValidationError):
                        raise
                    typed_error = call_handler.traducir_error(error)
                    if typed_error is None:
                        raise
                    if not call_handler.debe_reintentar(error) or intento == self.max_intentos:
                        if typed_error is error:
                            raise
                        raise typed_error from error
                sleep(jitter(intento, self.retry_base_seconds, self.retry_max_seconds, error=error))
                continue
            try:
                return self.validate(answer, schema)
            except ValidationError as error:
                # La respuesta todavía no pasó los controles de salida: no la
                # incluyas en los errores que podrían mostrarse en la terminal.
                detalle = error.json(include_input=False, include_url=False, include_context=False)
                errores_previos += f"Intento {intento}: {detalle}\n\n"
                if intento < self.max_intentos:
                    mensajes_actuales = messages.copy()
                    mensajes_actuales.append({
                        "role": "user",
                        "content": (
                            f"Estos fueron los errores de tus respuestas anteriores:\n{errores_previos}\n"
                            "Corregilos y devolvé únicamente un JSON válido que cumpla "
                            f"el contrato {schema.__name__}."
                        ),
                    })
                    sleep(jitter(intento, self.retry_base_seconds, self.retry_max_seconds))

        raise ContratoInvalidoError(
            f"Se agotaron los {self.max_intentos} intentos. "
            f"La respuesta del modelo no cumple el contrato {schema.__name__}:\n{errores_previos}"
        )
