"""Contratos Pydantic para soporte, moderación, consultas y jueces de respuestas."""

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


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


class QueryRewritingResponse(BaseModel):
    """Exige una consulta de texto no vacía, sin campos adicionales."""

    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    consulta: str = Field(min_length=1)


class RAGResponse(BaseModel):
    """Respuesta RAG con IDs de citas verificados contra los chunks recuperados."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    respuesta: str = Field(min_length=1)
    citas: list[str]
    abstencion: bool


class MultiQueryResponse(BaseModel):
    """Entre una y tres variantes de texto no vacías, sin campos adicionales."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    consultas: list[Annotated[str, StringConstraints(
        strip_whitespace=True, strict=True, min_length=1,
    )]] = Field(min_length=1, max_length=3)


class AfirmacionFaithfulness(BaseModel):
    """Una afirmación verificable y un booleano JSON estricto sobre su respaldo."""

    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    texto: str = Field(min_length=1)
    respaldada: bool


class FaithfulnessResponse(BaseModel):
    """Permite una lista vacía cuando la respuesta no contiene afirmaciones."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    afirmaciones: list[AfirmacionFaithfulness]


class RelevanciaCorrectitudResponse(BaseModel):
    """Dos puntajes enteros de 1 a 5, sin cadenas, booleanos ni campos extra."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    relevancia: int = Field(ge=1, le=5, strict=True)
    correctitud: int = Field(ge=1, le=5, strict=True)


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
