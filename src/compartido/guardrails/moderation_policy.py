import json

from src.compartido.rutas import RAIZ
from src.compartido.errors import ConsultaInvalidaError
from src.compartido.registros.query_log import QueryLog


THRESHOLDS_PATH = RAIZ / "config" / "moderation_thresholds.json"


def load_thresholds() -> dict:
    """Carga y comprueba los umbrales editables de la moderación."""
    try:
        thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ValueError(f"No se pudieron cargar los umbrales de moderación: {error}") from error

    if not isinstance(thresholds, dict) or "default" not in thresholds:
        raise ValueError("Los umbrales de moderación deben incluir una tabla default.")
    for category, limits in thresholds.items():
        if not isinstance(limits, dict) or set(limits) != {"permitir", "bloquear"}:
            raise ValueError(f"Los umbrales de {category} deben incluir solo permitir y bloquear.")
        values = [limits[key] for key in ("permitir", "bloquear")]
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values):
            raise ValueError(f"Los umbrales de {category} deben ser números entre 0 y 1.")
        if not values[0] < values[1]:
            raise ValueError(f"Los umbrales de {category} deben cumplir permitir < bloquear.")
    return thresholds


def evaluate_scores(scores: dict, thresholds: dict) -> dict:
    """Agrupa variantes por su score máximo y elige Block > Flag > Allow."""
    if not isinstance(scores, dict) or not scores:
        raise ValueError("La moderación debe devolver scores no vacíos.")
    grouped = {}
    for category, score in scores.items():
        if not isinstance(category, str) or not category:
            raise ValueError("Las categorías de moderación deben tener un nombre.")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"El score de {category} debe ser un número entre 0 y 1.")
        main_category = category.split("/", 1)[0]
        grouped[main_category] = max(grouped.get(main_category, 0), score)

    details = {}
    priority = {"Allow": 0, "Flag": 1, "Block": 2}
    overall = "Allow"
    for category, score in grouped.items():
        limits = thresholds.get(category, thresholds["default"])
        if score >= limits["bloquear"]:
            action = "Block"
        elif score >= limits["permitir"]:
            action = "Flag"
        else:
            action = "Allow"
        details[category] = {"score": score, "action": action}
        if priority[action] > priority[overall]:
            overall = action
    return {"action": overall, "details": details}


def apply_moderation_policy(scores: dict, thresholds: dict, *, etapa: str, query_log: QueryLog | None = None) -> dict:
    """Comparte la decisión y presentación de scores entre ambos moderadores."""
    if etapa not in ("entrada", "salida"):
        raise ValueError("La etapa de moderación debe ser entrada o salida.")
    subject = "Consulta" if etapa == "entrada" else "Respuesta"
    error_type = ConsultaInvalidaError if etapa == "entrada" else RuntimeError
    result = {"etapa": etapa, "scores": scores, **evaluate_scores(scores, thresholds)}
    if query_log is not None:
        query_log.record_moderation(result)
    if result["action"] == "Block":
        raise error_type(f"{subject} bloqueada por los scores de moderación.")
    if result["action"] == "Flag":
        raise error_type(f"{subject} detenida para revisión: decisión Flag de moderación.")
    return result
