import tomllib
from math import isfinite
from pathlib import Path


class ModelOrder:
    """Mantiene la prioridad de los modelos configurados, uno por proveedor."""

    SUPPORTED_PROVIDERS = ("gemini", "openai", "nvidia")

    def __init__(self, providers: list[str]):
        if not isinstance(providers, list) or not providers:
            raise ValueError("LLM_PROVIDERS debe ser una lista no vacía en config.toml.")
        self.providers = [self._normalize(provider) for provider in providers]
        if len(set(self.providers)) != len(self.providers):
            raise ValueError("LLM_PROVIDERS no puede contener proveedores repetidos.")

    def _normalize(self, provider: str) -> str:
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("Cada proveedor debe ser un texto no vacío.")
        provider = provider.strip().lower()
        if provider not in self.SUPPORTED_PROVIDERS:
            raise ValueError(f"El proveedor '{provider}' todavía no está implementado.")
        return provider

    def ordered(self, preferred: str | None = None) -> list[str]:
        """Devuelve una copia del orden y permite priorizar un proveedor explícito."""
        if preferred is None:
            return self.providers.copy()
        preferred = self._normalize(preferred)
        return [preferred] + [provider for provider in self.providers if provider != preferred]


def validate_retry_delays(base_seconds: float, max_seconds: float) -> None:
    for value in (base_seconds, max_seconds):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("Los tiempos de retry deben ser números finitos mayores o iguales a cero.")
    if max_seconds < base_seconds:
        raise ValueError("RETRY_MAX_SECONDS debe ser mayor o igual a RETRY_BASE_SECONDS.")


class AppConfig:
    """Carga las opciones generales de config.toml."""

    def __init__(self, config_path: Path, prompt_path: Path | None = None):
        settings = self._leer_configuracion(config_path)
        self.rag = settings.get("RAG", {})
        if not isinstance(self.rag, dict):
            raise ValueError("RAG debe ser una tabla en config.toml.")
        self.model_order = ModelOrder(settings.get("LLM_PROVIDERS"))
        self.llm_prices = self._leer_precios(settings)
        prompt_file = prompt_path if prompt_path is not None else self._leer_texto(settings, "PROMPT_FILE")
        self.prompt_path = (config_path.resolve().parent / prompt_file).resolve()
        if prompt_path is not None and not self.prompt_path.is_file():
            raise ValueError(f"No se encontró el archivo del prompt: {self.prompt_path}")
        log_file = self._leer_texto(settings, "LOG_FILE", "../data/logs/queries.jsonl")
        self.log_path = (config_path.resolve().parent / log_file).resolve()
        self.input_moderation_provider = self._leer_texto(settings, "INPUT_MODERATION_FALLBACK_PROVIDER", "gemini").lower()
        if self.input_moderation_provider not in ("gemini", "nvidia"):
            raise ValueError("INPUT_MODERATION_FALLBACK_PROVIDER debe ser gemini o nvidia, con credenciales distintas a OpenAI.")
        input_prompt = self._leer_texto(settings, "INPUT_MODERATION_PROMPT_FILE", "../prompts/input_moderation.yaml")
        self.input_moderation_prompt_path = (config_path.resolve().parent / input_prompt).resolve()
        self.output_moderation_order = ModelOrder(settings.get(
            "OUTPUT_MODERATION_PROVIDERS", ["nvidia", "openai", "gemini"],
        ))
        output_prompt = self._leer_texto(settings, "OUTPUT_MODERATION_PROMPT_FILE", "../prompts/output_moderation.yaml")
        self.output_moderation_prompt_path = (config_path.resolve().parent / output_prompt).resolve()
        self.max_intentos = settings.get("MAX_INTENTOS", 3)
        if type(self.max_intentos) is not int or self.max_intentos < 1:
            raise ValueError("MAX_INTENTOS debe ser un entero mayor que cero en config.toml.")
        self.llm_timeout_seconds = settings.get("LLM_TIMEOUT_SECONDS", 60.0)
        if (
            type(self.llm_timeout_seconds) not in (int, float)
            or not isfinite(self.llm_timeout_seconds) or self.llm_timeout_seconds <= 0
        ):
            raise ValueError("LLM_TIMEOUT_SECONDS debe ser un número finito mayor que cero en config.toml.")
        self.retry_base_seconds = settings.get("RETRY_BASE_SECONDS", 1.0)
        self.retry_max_seconds = settings.get("RETRY_MAX_SECONDS", 8.0)
        validate_retry_delays(self.retry_base_seconds, self.retry_max_seconds)

    def _leer_configuracion(self, config_path: Path) -> dict:
        try:
            with config_path.open("rb") as file:
                return tomllib.load(file)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise ValueError(f"No se pudo cargar la configuración {config_path}: {error}") from error

    def _leer_texto(self, settings: dict, name: str, default=None) -> str:
        value = settings.get(name, default)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} debe ser un texto no vacío en config.toml.")
        return value.strip()

    def _leer_precios(self, settings: dict) -> list[dict]:
        prices = settings.get("LLM_PRICES", [])
        if not isinstance(prices, list):
            raise ValueError("LLM_PRICES debe ser una lista de tarifas en config.toml.")
        models = set()
        for price in prices:
            if not isinstance(price, dict):
                raise ValueError("Cada tarifa de LLM_PRICES debe ser una tabla.")
            provider = self._leer_texto(price, "provider")
            model = self._leer_texto(price, "model")
            price["provider"], price["model"] = provider, model
            if provider not in ("openai", "gemini", "nvidia") or (provider, model) in models:
                raise ValueError("LLM_PRICES debe usar proveedores conocidos y no repetir proveedor/modelo.")
            models.add((provider, model))
            for field in ("prompt_usd_per_token", "completion_usd_per_token", "cached_prompt_usd_per_token"):
                if field == "cached_prompt_usd_per_token" and field not in price:
                    continue
                rate = price.get(field)
                if type(rate) not in (int, float) or not isfinite(rate) or rate < 0:
                    raise ValueError(f"{field} debe ser un número finito mayor o igual a cero en LLM_PRICES.")
        return prices
