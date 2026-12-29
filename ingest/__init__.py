"""Preparación y mantenimiento del corpus que utiliza RAG.

Incluye chunking, embeddings, actualización del NPZ, carga en Chroma
y herramientas para inspeccionar los índices. No genera respuestas.

Ingesta completa: python -m ingest --strategy sections
Las etapas también se pueden ejecutar por separado.
"""
