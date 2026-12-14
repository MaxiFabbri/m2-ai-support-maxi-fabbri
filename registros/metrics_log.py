import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

def normalizar_usage(usage, provider: str) -> dict:
    """Traduce los nombres de los SDK sin inventar consumos que no informaron."""
    def leer(objeto, nombre):
        valor = objeto.get(nombre) if isinstance(objeto, dict) else getattr(objeto, nombre, None)
        return valor if type(valor) is int and valor >= 0 else None

    if provider == "gemini":
        prompt = leer(usage, "prompt_token_count")
        completion = leer(usage, "candidates_token_count")
        thoughts = leer(usage, "thoughts_token_count")
        if completion is not None or thoughts is not None:
            completion = (completion or 0) + (thoughts or 0)
        total = leer(usage, "total_token_count")
        cached = leer(usage, "cached_content_token_count")
    else:
        prompt = leer(usage, "prompt_tokens")
        completion = leer(usage, "completion_tokens")
        total = leer(usage, "total_tokens")
        details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else getattr(usage, "prompt_tokens_details", None)
        cached = leer(details, "cached_tokens")

    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cached_prompt_tokens": cached or 0,
    }


class MetricsLog:
    """Acumula las llamadas de una consulta y agrega una línea al JSONL."""

    def __init__(self, request_id: str | None = None):
        project_dir = Path(__file__).resolve().parent.parent
        self.path = project_dir / "data" / "metrics.jsonl"
        self.request_id = request_id if request_id is not None else str(uuid4())
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.status = "pending"

        self.error_type = None
        self.prices = []
        self.calls = []
        self.latency_s: float | None = None

    def record_call(self, stage, provider, model, usage, latency_s, error=None) -> None:
        """Guarda cada intento, incluso si después hay un retry o un fallback."""
        tokens = normalizar_usage(usage, provider)
        price = next((item for item in self.prices
                      if item["provider"] == provider and item["model"] == model), None)
        self.calls.append({
            "stage": stage,
            "provider": provider,
            "model": model,
            "status": "error" if error is not None else "received",
            "error_type": type(error).__name__ if error is not None else None,
            **tokens,
            "latency_s": round(latency_s, 6),
            "cost_usd": self._calcular_costo(tokens, price),
            "pricing": price.copy() if price is not None else None,
        })

    def _calcular_costo(self, tokens, price):
        if price is None:
            return None
        # Una tarifa gratuita es conocida aunque el endpoint no informe tokens.
        if price["prompt_usd_per_token"] == price["completion_usd_per_token"] == 0:
            return 0.0
        prompt, completion = tokens["prompt_tokens"], tokens["completion_tokens"]
        if prompt is None or completion is None:
            return None
        cached = tokens["cached_prompt_tokens"]
        cached_rate = price.get("cached_prompt_usd_per_token", price["prompt_usd_per_token"])
        return round((prompt - cached) * price["prompt_usd_per_token"]
                     + cached * cached_rate
                     + completion * price["completion_usd_per_token"], 12)

    def _resumir(self, calls):
        """Suma lo informado y señala si faltó usage en algún intento."""
        result = {"calls_count": len(calls)}
        token_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        for field in token_fields:
            values = [call[field] for call in calls if call[field] is not None]
            result[field] = sum(values) if values or not calls else None
        result["usage_complete"] = all(call[field] is not None for call in calls for field in token_fields)
        result["llm_latency_s"] = round(sum(call["latency_s"] for call in calls), 6)
        costs = [call["cost_usd"] for call in calls]
        result["cost_usd"] = round(sum(costs), 12) if all(cost is not None for cost in costs) else None
        return result

    def save(self) -> None:
        """Agrega una línea UTF-8 sin sobrescribir las consultas anteriores."""
        record = {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "status": self.status,
            "error_type": self.error_type,
            **self._resumir(self.calls),
            "latency_s": self.latency_s,
            "stages": {
                stage: self._resumir([call for call in self.calls if call["stage"] == stage])
                for stage in ("input_moderation", "support", "output_moderation")
            },
            "calls": self.calls,
        }
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(line)
