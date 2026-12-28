"""Métricas de recuperación sobre chunks y grupos de frases de evidencia.

Este módulo solo calcula métricas: no busca en Chroma ni llama a modelos.
"""

import re
from statistics import mean


def normalizar_texto(texto):
    """Ignora mayúsculas, espacios repetidos y marcas Markdown simples."""
    texto = re.sub(r"[*`]", "", texto)
    return re.sub(r"\s+", " ", texto).strip().lower()


def validar_evidencia(evidencia):
    """Cada grupo representa una evidencia con una o más frases alternativas."""
    if not isinstance(evidencia, list) or not evidencia or any(
        not isinstance(grupo, list) or not grupo or any(
            not isinstance(frase, str) or not normalizar_texto(frase) for frase in grupo
        )
        for grupo in evidencia
    ):
        raise ValueError("La evidencia debe ser una lista de listas de frases no vacías.")


def cubre(texto, alternativas):
    """Una evidencia se cubre si alguna frase alternativa aparece en el chunk."""
    texto = normalizar_texto(texto)
    return any(normalizar_texto(frase) in texto for frase in alternativas)


def metricas(resultados, evidencia, k):
    """Calcula Precision@k, recall de evidencias, hit y reciprocal rank.

    Precision cuenta chunks relevantes; recall cuenta grupos de evidencia.
    Si llegan menos de k chunks, las posiciones faltantes no aportan aciertos.
    """
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un entero mayor que cero.")
    validar_evidencia(evidencia)
    textos = [chunk["texto"] for chunk in resultados[:k]]
    relevantes = [any(cubre(texto, grupo) for grupo in evidencia) for texto in textos]
    cubiertas = sum(any(cubre(texto, grupo) for texto in textos) for grupo in evidencia)
    posicion = next((
        numero for numero, relevante in enumerate(relevantes, start=1) if relevante
    ), None)
    return {
        "precision": sum(relevantes) / k,
        "recall": cubiertas / len(evidencia),
        "hit": 1.0 if posicion is not None else 0.0,
        "rr": 1 / posicion if posicion is not None else 0.0,
        "chunks_recuperados": len(textos),
        "chunks_relevantes": sum(relevantes),
        "evidencias_cubiertas": cubiertas,
        "evidencias_totales": len(evidencia),
    }


def resumir_metricas(evaluaciones):
    """Promedia las métricas por pregunta; el promedio de rr se llama MRR."""
    if not evaluaciones:
        raise ValueError("No hay preguntas evaluadas para calcular el resumen.")
    return {
        "precision": mean(fila["precision"] for fila in evaluaciones),
        "recall": mean(fila["recall"] for fila in evaluaciones),
        "hit": mean(fila["hit"] for fila in evaluaciones),
        "mrr": mean(fila["rr"] for fila in evaluaciones),
    }
