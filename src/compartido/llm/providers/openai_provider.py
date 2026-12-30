from openai import OpenAI

from .base import Provider
from src.compartido.errors import RespuestaVaciaError


class OpenAIProvider(Provider):
    """Ofrece chat y embeddings como operaciones separadas."""

    def ask(self, messages, parameters) -> str:
        self.last_usage = None
        response = self._consultar_api(messages, parameters)
        self.last_usage = response.usage
        return self._obtener_texto(response)

    def _crear_cliente(self, max_retries=0):
        api_key = self.leer_variable_entorno("OPENAI_API_KEY")
        opciones = {}
        if self.timeout_seconds is not None:
            opciones["timeout"] = self.timeout_seconds
        return OpenAI(api_key=api_key, max_retries=max_retries, **opciones)

    def _consultar_api(self, messages: list[dict[str, str]], parameters: dict):
        self.model = self.model_override or self.leer_variable_entorno("OPENAI_MODEL_ID")
        with self._crear_cliente() as client:
            return client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=parameters["max_output_tokens"],
                temperature=parameters["temperature"],
                top_p=parameters["top_p"],
            )

    def _obtener_texto(self, response) -> str:
        text = response.choices[0].message.content if response.choices else None
        if not text:
            raise RespuestaVaciaError("OpenAI no devolvió texto para este prompt.")
        return text

    def embed(self, textos, modelo):
        """Devuelve un vector por texto, manteniendo el orden de entrada."""
        self.last_usage = None
        if not textos:
            raise ValueError("Se requiere al menos un texto para generar embeddings.")
        if not modelo.strip():
            raise ValueError("Se debe indicar el modelo de embeddings.")

        # Chat conserva los reintentos de M1. Embeddings usa los del SDK.
        with self._crear_cliente(max_retries=2) as cliente:
            respuesta = cliente.embeddings.create(
                model=modelo,
                input=textos,
                encoding_format="float",
            )
        self.last_usage = respuesta.usage
        datos = sorted(respuesta.data, key=lambda item: item.index)
        if [item.index for item in datos] != list(range(len(textos))):
            raise RespuestaVaciaError("OpenAI no devolvió un vector por cada texto enviado.")
        return [item.embedding for item in datos]
