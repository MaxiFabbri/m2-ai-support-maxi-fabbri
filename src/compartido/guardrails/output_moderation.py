import os

from src.compartido.errors import (
    ContratoInvalidoError, RespuestaVaciaError, CredencialesInvalidasError,
    PermisoDenegadoError, LimiteSolicitudesError, ErrorConfiguracion,
    ProveedorNoDisponibleError, TiempoEsperaAgotadoError,
)
from src.compartido.guardrails.moderation_policy import apply_moderation_policy
from src.compartido.schemas import OutputModerationResponse
from src.compartido.llm.prompt_builder import PromptBuilder
from src.compartido.llm.call_handler import CallHandler
from src.compartido.registros.query_log import QueryLog
from src.compartido.llm.response_validator import ResponseValidator
from src.compartido.llm.router import Router
from src.compartido.guardrails.sanitizer import sanitize_user


class OutputModerator:
    """Evalúa el texto de answer y actions antes de mostrar la respuesta."""

    def __init__(self, config, support_router, metrics=None):
        self.config = config
        self.support_router = support_router
        self.metrics = metrics
        self.last_usage = None
        self.calls = CallHandler(config)

    def moderate(self, response_text: str, thresholds: dict, *, query_log: QueryLog | None = None) -> dict:
        self.last_usage = None
        if query_log is not None:
            query_log.set_stage("sanitizacion_salida")
        if not response_text.strip() or not sanitize_user(response_text):
            if query_log is not None:
                query_log.action = "Block"
            raise RuntimeError("Respuesta bloqueada por el control local de seguridad.")

        if query_log is not None:
            query_log.set_stage("moderacion_salida")
        builder = PromptBuilder(response_text, self.config.output_moderation_prompt_path)
        messages = builder.build_messages()
        providers = self.config.output_moderation_order.ordered()
        support_provider = self.support_router.primary
        support_model = self.support_router.adapters[support_provider].model
        last_error = ErrorConfiguracion("El evaluador debe usar otro modelo distinto al de soporte.")
        for provider in providers:
            model_id = os.getenv("OUTPUT_MODERATION_MODEL_ID", "").strip() if provider == providers[0] else ""
            model_id = model_id or os.getenv(f"{provider.upper()}_MODEL_ID", "").strip()
            if provider == support_provider and model_id == support_model:
                if query_log is not None:
                    query_log.record_output_model(provider, model_id, ErrorConfiguracion("Modelo de soporte omitido."))
                continue
            try:
                validated = self.evaluar_con_modelo(provider, model_id, messages, builder.parameters)
            except (
                CredencialesInvalidasError, PermisoDenegadoError,
                LimiteSolicitudesError, ErrorConfiguracion,
                ProveedorNoDisponibleError, TiempoEsperaAgotadoError,
                RespuestaVaciaError, ContratoInvalidoError,
            ) as error:
                last_error = error
                if query_log is not None:
                    query_log.record_output_model(provider, model_id or None, error)
            else:
                if query_log is not None:
                    query_log.record_output_model(provider, model_id)
                # Una decisión válida Flag/Block no provoca un cambio de moderador.
                return apply_moderation_policy(validated.scores, thresholds, etapa="salida", query_log=query_log)
        raise last_error

    def evaluar_con_modelo(self, provider, model_id, messages, parameters):
        if not model_id:
            raise ErrorConfiguracion(
                f"Completá {provider.upper()}_MODEL_ID (o OUTPUT_MODERATION_MODEL_ID para el primer evaluador)."
            )
        judge = Router(self.config, provider, model_id=model_id)
        judge.metrics = self.metrics
        judge.stage = "output_moderation"
        validated = self.calls.llamar(lambda: ResponseValidator.validate(
            judge.ask(messages, parameters), OutputModerationResponse,
        ))
        self.last_usage = judge.obtener_usage()
        return validated
