import os
from time import perf_counter

from src.compartido.config import AppConfig
from src.compartido.errors import (
    ContratoInvalidoError, RespuestaVaciaError, SolicitudFallidaError,
    CredencialesInvalidasError, PermisoDenegadoError, LimiteSolicitudesError,
    ErrorConfiguracion, ProveedorNoDisponibleError, TiempoEsperaAgotadoError,
)
from src.compartido.llm.call_handler import CallHandler
from src.compartido.llm.providers import NvidiaProvider, OpenAIProvider
from src.compartido.llm.providers.gemini_provider import GeminiProvider
from src.compartido.llm.response_validator import ResponseValidator
from src.compartido.schemas import SupportResponse


class Router:
    """Delega llamadas y coordina validación y fallback del modelo de soporte."""

    def __init__(self, config: AppConfig, provider=None, *, model_id: str | None = None):
        self.config = config
        self.metrics = None
        self.stage = "support"
        self.adapters = self._crear_adaptadores()
        self.provider_order = config.model_order.ordered(provider)
        self.primary = self.provider_order[0]
        self._validar_proveedor()
        if model_id is not None:
            self.adapters[self.primary].model_override = model_id

    def _crear_adaptadores(self) -> dict:
        return {
            "gemini": GeminiProvider(timeout_seconds=self.config.llm_timeout_seconds),
            "openai": OpenAIProvider(timeout_seconds=self.config.llm_timeout_seconds),
            "nvidia": NvidiaProvider(timeout_seconds=self.config.llm_timeout_seconds),
        }

    def _validar_proveedor(self) -> None:
        if self.primary not in self.adapters:
            raise ValueError(f"El proveedor '{self.primary}' todavía no está implementado.")

    def ask(self, messages, parameters) -> str:
        adapter = self.adapters[self.primary]
        # Evita reutilizar el usage del intento anterior si este falla.
        adapter.last_usage = None
        started = perf_counter()
        error = None
        try:
            return adapter.ask(messages, parameters)
        except Exception as caught:
            error = caught
            raise
        finally:
            if self.metrics is not None:
                model = adapter.model_override or os.getenv(f"{self.primary.upper()}_MODEL_ID", "").strip() or adapter.model
                self.metrics.record_call(
                    self.stage, self.primary, model, adapter.last_usage,
                    perf_counter() - started, error,
                )

    def seleccionar_proveedor(self, provider: str) -> None:
        if provider not in self.provider_order:
            raise ValueError("El proveedor no forma parte del orden configurado.")
        self.primary = provider

    def obtener_usage(self):
        return self.adapters[self.primary].last_usage

    def obtener_respuesta_validada(self, messages, parameters, *, query_log=None) -> SupportResponse:
        """Valida y reintenta antes de cambiar de proveedor por un fallo técnico."""
        validator = ResponseValidator(
            self.config.max_intentos, self.config.retry_base_seconds,
            self.config.retry_max_seconds,
        )
        calls = CallHandler(self.config)
        for provider in self.provider_order:
            self.seleccionar_proveedor(provider)
            try:
                response = validator.request_and_validate(
                    lambda current_messages: self.ask(current_messages, parameters),
                    messages, SupportResponse, call_handler=calls,
                )
            except (
                CredencialesInvalidasError, PermisoDenegadoError,
                LimiteSolicitudesError, ErrorConfiguracion,
                ProveedorNoDisponibleError, TiempoEsperaAgotadoError,
                RespuestaVaciaError, ContratoInvalidoError, SolicitudFallidaError,
            ) as error:
                self._registrar_proveedor(provider, query_log, error)
                if provider == self.provider_order[-1]:
                    raise
            else:
                self._registrar_proveedor(provider, query_log)
                return response

    def _registrar_proveedor(self, provider, query_log, error=None) -> None:
        if query_log is not None:
            model = self.adapters[provider].model
            query_log.record_support_model(provider, model, error)
