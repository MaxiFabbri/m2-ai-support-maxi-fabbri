"""Reescribe una consulta con M1 y conserva la original como fallback."""

from pathlib import Path

from src.rag.mejoras.query_generation import generar_consulta_validada
from src.compartido.schemas import QueryRewritingResponse


class QueryRewriter:
    def __init__(self, router, archivo_prompt):
        self.router = router
        self.archivo_prompt = Path(archivo_prompt)
        self.version = None
        self.aplicado = False
        self.motivo_fallback = None
        self.segundos = 0.0

    def reescribir(self, pregunta):
        """Devuelve el texto para buscar; la pregunta original no se modifica."""
        self.version = None
        self.aplicado = False
        self.motivo_fallback = None
        self.segundos = 0.0
        resultado = generar_consulta_validada(
            pregunta, self.router, self.archivo_prompt, QueryRewritingResponse,
            mensaje_contrato="La respuesta no cumple el contrato: JSON con una consulta de texto no vacía y sin campos adicionales.",
        )
        self.version = resultado["version"]
        self.motivo_fallback = resultado["motivo_fallback"]
        self.segundos = resultado["segundos"]
        reescritura = resultado["respuesta"]
        if reescritura is None:
            return pregunta
        self.aplicado = True
        return reescritura.consulta
