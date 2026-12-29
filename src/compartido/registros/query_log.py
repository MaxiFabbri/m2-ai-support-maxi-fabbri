import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


LOG_LOCK = Lock()


class QueryLog:
    """Acumula el resultado de una consulta y lo agrega al archivo JSONL."""

    def __init__(self, question: str, path: Path, *, only_moderation: bool = False):
        self.path = Path(path)
        self.question = question
        self.only_moderation = only_moderation
        self.stage = "sanitizacion_entrada"
        self.action = "Error"
        self.scores = {}
        self.moderation_actions = {}
        self.input_fallback = None
        self.support_models = []
        self.output_models = []
        self.response = None
        self.category = None
        self.confidence = None
        self.actions = None
        self.citas = None
        self.abstencion = None
        self.rejection_cause = None
        self.error_type = None

    def set_stage(self, stage: str) -> None:
        self.stage = stage
        self.action = "Error"

    def record_moderation(self, result: dict) -> None:
        phase = result["etapa"]
        self.scores[phase] = result["scores"].copy()
        self.moderation_actions[phase] = result["action"]
        self.action = result["action"]

    def approve(self, response=None) -> None:
        self.action = "Allow"
        if response is not None:
            self.response = response.answer
            self.category = response.category.value
            self.confidence = response.confidence
            self.actions = response.actions.copy()

    def record_input_fallback(self, provider: str, error: Exception) -> None:
        self.input_fallback = {"proveedor": provider, "tipo_error_principal": type(error).__name__}

    def approve_rag(self, response) -> None:
        """Registra el contrato de RAG sin inventar categoría ni confianza."""
        self.action = "Allow"
        self.response = response.respuesta
        self.citas = response.citas.copy()
        self.abstencion = response.abstencion

    def record_support_model(self, provider: str, model: str | None, error: Exception | None = None) -> None:
        self.support_models.append({
            "proveedor": provider,
            "modelo": model,
            "tipo_error": type(error).__name__ if error is not None else None,
        })

    def reject(self, error: Exception) -> None:
        self.rejection_cause = self.stage
        self.error_type = type(error).__name__
        self.response = None
        self.category = None
        self.confidence = None
        self.actions = None
        self.citas = None
        self.abstencion = None
        if self.action == "Allow":
            self.action = "Error"

    def record_output_model(self, provider: str, model: str | None, error: Exception | None = None) -> None:
        self.output_models.append({
            "proveedor": provider,
            "modelo": model,
            "tipo_error": type(error).__name__ if error is not None else None,
        })

    def save(self) -> None:
        record = {
            "fecha": datetime.now(timezone.utc).isoformat(),
            "pregunta": self.question,
            "accion": self.action,
            "respuesta": self.response,
            "causa_rechazo": self.rejection_cause,
        }
        if self.scores:
            record["scores_moderacion"] = self.scores
            record["acciones_moderacion"] = self.moderation_actions
        if self.input_fallback is not None:
            record["moderacion_entrada_alternativa"] = self.input_fallback
        if self.support_models:
            record["modelos_soporte"] = self.support_models
        if self.output_models:
            record["modelos_moderacion_salida"] = self.output_models
        if self.category is not None:
            record["categoria"] = self.category
            record["confidence"] = self.confidence
            record["actions"] = self.actions
        if self.citas is not None:
            record["citas"] = self.citas
            record["abstencion"] = self.abstencion
        if self.error_type is not None:
            record["tipo_error"] = self.error_type
        if self.only_moderation:
            record["solo_moderacion"] = True
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        with LOG_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line)
