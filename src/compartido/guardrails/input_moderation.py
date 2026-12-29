import os
from time import perf_counter

from openai import OpenAI

from src.compartido.rutas import RAIZ
from src.compartido.config import AppConfig
from src.compartido.llm.call_handler import CallHandler
from src.compartido.errors import (
    ConsultaInvalidaError, ContratoInvalidoError, RespuestaVaciaError, CredencialesInvalidasError,
    PermisoDenegadoError, LimiteSolicitudesError, ErrorConfiguracion,
    ProveedorNoDisponibleError, TiempoEsperaAgotadoError,
)
from src.compartido.schemas import ModerationResponse
from src.compartido.guardrails.moderation_policy import apply_moderation_policy, load_thresholds
from src.compartido.guardrails.sanitizer import sanitize_user
from src.compartido.registros.query_log import QueryLog
from src.compartido.llm.prompt_builder import PromptBuilder
from src.compartido.llm.response_validator import ResponseValidator
from src.compartido.llm.router import Router


class InputModerator:
    """Usa la moderación principal y una alternativa ante fallos técnicos."""

    def __init__(self, config, metrics=None):
        self.config = config
        self.calls = CallHandler(config)
        self.metrics = metrics

    def moderate(self, texto, primary_request, query_log=None):
        try:
            return self.calls.llamar(lambda: self.moderar_principal(texto, primary_request))
        except (
            CredencialesInvalidasError, PermisoDenegadoError,
            LimiteSolicitudesError, ProveedorNoDisponibleError,
            TiempoEsperaAgotadoError, RespuestaVaciaError,
            ContratoInvalidoError, ErrorConfiguracion,
        ) as error:
            if query_log is not None:
                query_log.record_input_fallback(self.config.input_moderation_provider, error)
            return self.moderar_alternativa(texto)

    def moderar_principal(self, texto, primary_request):
        started = perf_counter()
        error = None
        try:
            return ResponseValidator.validate(primary_request(texto), ModerationResponse)
        except Exception as caught:
            error = caught
            raise
        finally:
            if self.metrics is not None:
                # Moderations no devuelve usage de tokens; no se estima por texto.
                self.metrics.record_call(
                    "input_moderation", "openai", "omni-moderation-latest", None,
                    perf_counter() - started, error,
                )

    def moderar_alternativa(self, texto):
        provider = self.config.input_moderation_provider
        model_id = os.getenv("INPUT_MODERATION_MODEL_ID", "").strip() or None
        builder = PromptBuilder(texto, self.config.input_moderation_prompt_path)
        router = Router(self.config, provider, model_id=model_id)
        router.metrics = self.metrics
        router.stage = "input_moderation"
        return self.calls.llamar(lambda: ResponseValidator.validate(
            router.ask(builder.build_messages(), builder.parameters), ModerationResponse,
        ))


def moderate_openai(texto: str) -> dict:
    """Obtiene la clasificación de OpenAI sin generar una respuesta de soporte."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ErrorConfiguracion("Completá OPENAI_API_KEY en el archivo .env para usar la moderación.")

    with OpenAI(api_key=api_key, max_retries=0, timeout=30) as client:
        resp = client.moderations.create(model="omni-moderation-latest", input=texto)

    if not resp.results:
        raise RespuestaVaciaError("OpenAI no devolvió resultados de moderación.")
    result = resp.results[0].model_dump(by_alias=True)
    return {
        "scores": result.get("category_scores"),
    }


def moderation_middleware(texto: str, thresholds: dict | None = None, *, query_log: QueryLog | None = None, config: AppConfig | None = None, metrics=None) -> dict:
    """Sanitiza y clasifica la entrada con la API Moderations."""
    if query_log is not None:
        query_log.set_stage("sanitizacion_entrada")
    if not texto.strip() or not sanitize_user(texto):
        if query_log is not None:
            query_log.action = "Block"
        raise ConsultaInvalidaError("Consulta bloqueada por el control local de seguridad.")

    if query_log is not None:
        query_log.set_stage("moderacion_entrada")
    if thresholds is None:
        thresholds = load_thresholds()
    if config is None:
        config = AppConfig(RAIZ / "config" / "config.toml")
    moderator = InputModerator(config, metrics)
    validated_response = moderator.moderate(texto, moderate_openai, query_log)
    return apply_moderation_policy(validated_response.scores, thresholds, etapa="entrada", query_log=query_log)
