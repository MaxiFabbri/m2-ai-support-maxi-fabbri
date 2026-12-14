"""Contratos Pydantic para soporte y moderación de entrada y salida."""

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    OTHER = "other"


class SupportResponse(BaseModel):
    """Define los campos y las reglas de una respuesta de soporte válida."""

    # Rechaza campos que no pertenecen al contrato.
    model_config = {"extra": "forbid"}

    answer: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1, strict=True, allow_inf_nan=False)
    category: Category
    actions: list[str]


class ModerationResponse(BaseModel):
    """Valida los scores recibidos antes de aplicar la política de umbrales."""

    scores: dict[str, Annotated[float, Field(ge=0, le=1, strict=True, allow_inf_nan=False)]] = Field(min_length=1)

    @field_validator("scores")
    @classmethod
    def validar_categorias(cls, scores: dict[str, float]) -> dict[str, float]:
        principales = {"sexual", "harassment", "hate", "illicit", "self-harm", "violence"}
        faltantes = principales - scores.keys()
        if faltantes:
            raise ValueError(f"Faltan categorías principales: {', '.join(sorted(faltantes))}.")
        if any(not category.strip() for category in scores):
            raise ValueError("Las categorías deben tener un nombre no vacío.")
        return scores


class OutputModerationResponse(ModerationResponse):
    """Exige también el score de privacidad al modelo evaluador de salida."""

    @field_validator("scores")
    @classmethod
    def validar_privacidad(cls, scores: dict[str, float]) -> dict[str, float]:
        if "privacy" not in scores:
            raise ValueError("Falta la categoría privacy.")
        return scores
