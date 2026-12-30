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


def preparar_generador_embeddings(modelo, configuracion, textos, *, metricas=None):
    """Valida los textos y devuelve una función que genera vectores por lote.

    El modelo local se carga una vez. El conteo de tokens queda antes de la
    generación para poder medir ambos procesos por separado en la ingesta.
    Si se recibe un diccionario de métricas, se completa sin cambiar el retorno.
    """
    validar_config_embedding(modelo, configuracion)
    if not isinstance(textos, list) or not textos or any(
        not isinstance(texto, str) or not texto.strip() for texto in textos
    ):
        raise ValueError("Se requiere una lista no vacía de textos con contenido.")

    if configuracion["provider"] == "openai":
        codificador = tiktoken.get_encoding("cl100k_base")
        largos = [len(codificador.encode(texto, disallowed_special=())) for texto in textos]
        ventana = 8192
        tokenizador = "cl100k_base"
        if any(largo > ventana for largo in largos):
            raise ValueError("Un texto supera 8192 tokens. Dividilo antes de generar embeddings.")
        proveedor = OpenAIProvider()
        if metricas is not None:
            metricas.update(tokens_api=0, solicitudes_api=0)

        def generar_vectores(lote):
            vectores = proveedor.embed(lote, modelo)
            if metricas is not None:
                metricas["solicitudes_api"] += 1
                tokens = getattr(proveedor.last_usage, "prompt_tokens", None)
                if type(tokens) is not int or tokens < 0:
                    metricas["tokens_api"] = None
                elif metricas["tokens_api"] is not None:
                    metricas["tokens_api"] += tokens
            return vectores
    else:
        ventana = configuracion["max_seq_length"]
        tokenizador = modelo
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
        generar_vectores = proveedor.embed
        if metricas is not None:
            metricas.update(tokens_api=0, solicitudes_api=0)

    cortados = sum(largo > ventana for largo in largos)
    if configuracion["provider"] == "local":
        print(f"Textos que se truncarán: {cortados}/{len(textos)}")
    if metricas is not None:
        metricas.update(
            tokens_modelo={
                "tokenizador": tokenizador,
                "incluye_tokens_especiales": configuracion["provider"] == "local",
                "ventana": ventana,
                "total": sum(largos),
                "minimo": min(largos),
                "promedio": round(sum(largos) / len(largos), 2),
                "maximo": max(largos),
            },
            chunks_truncados=cortados,
            porcentaje_truncados=round(100 * cortados / len(textos), 2),
            posiciones_truncadas=[i for i, largo in enumerate(largos) if largo > ventana],
        )
    return generar_vectores
