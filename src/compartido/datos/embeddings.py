"""Configuración y preparación de embeddings para el corpus y las consultas."""

import tiktoken

from src.compartido.errors import ErrorAplicacion
from src.compartido.llm.providers.local_provider import LocalProvider
from src.compartido.llm.providers.openai_provider import OpenAIProvider


def validar_config_embedding(modelo, configuracion):
    """Comprueba los parámetros que implementan los proveedores del proyecto."""
    if not isinstance(modelo, str) or not modelo.strip():
        raise ValueError("Se debe indicar el modelo de embeddings.")
    if not isinstance(configuracion, dict):
        raise ValueError("embedding_config debe ser un objeto JSON.")
    proveedor = configuracion.get("provider")
    if proveedor not in ("openai", "local"):
        raise ValueError('embedding_config debe indicar provider = "openai" o "local".')

    campos = {"provider"}
    if proveedor == "openai":
        if modelo not in {"text-embedding-3-small", "text-embedding-3-large"}:
            raise ValueError("El modelo de OpenAI debe ser text-embedding-3-small o text-embedding-3-large.")
    else:
        campos.update({"max_seq_length", "normalize_embeddings"})
        ventana = configuracion.get("max_seq_length")
        if type(ventana) is not int or ventana <= 0:
            raise ValueError("La ventana local debe ser un entero mayor que cero en max_seq_length.")
        if configuracion.get("normalize_embeddings") is not True:
            raise ValueError("El proveedor local requiere normalize_embeddings = true.")
    if set(configuracion) - campos:
        raise ValueError("embedding_config contiene parámetros que los proveedores del proyecto no implementan.")


def preparar_generador_embeddings(modelo, configuracion, textos):
    """Valida los textos y devuelve una función que genera vectores por lote.

    El modelo local se carga una vez. El conteo de tokens queda antes de la
    generación para poder medir ambos procesos por separado en la ingesta.
    """
    validar_config_embedding(modelo, configuracion)
    if not isinstance(textos, list) or not textos or any(
        not isinstance(texto, str) or not texto.strip() for texto in textos
    ):
        raise ValueError("Se requiere una lista no vacía de textos con contenido.")

    if configuracion["provider"] == "openai":
        codificador = tiktoken.get_encoding("cl100k_base")
        if any(len(codificador.encode(texto, disallowed_special=())) > 8192 for texto in textos):
            raise ValueError("Un texto supera 8192 tokens. Dividilo antes de generar embeddings.")
        proveedor = OpenAIProvider()

        def generar_vectores(lote):
            return proveedor.embed(lote, modelo)

        return generar_vectores

    ventana = configuracion["max_seq_length"]
    print(f"Cargando modelo local en CPU: {modelo} | Ventana: {ventana} tokens (la primera vez se descarga).")
    # Sentence Transformers se importa dentro de LocalProvider al instanciarlo.
    try:
        proveedor = LocalProvider(modelo, ventana)
    except ImportError as error:
        raise ErrorAplicacion(
            "Para usar el modelo local, instalá sus dependencias: "
            "python -m pip install -r requirements-local.txt"
        ) from error
    largos = proveedor.contar_tokens(textos)
    cortados = sum(largo > ventana for largo in largos)
    print(f"Textos que se truncarán: {cortados}/{len(textos)}")
    return proveedor.embed
