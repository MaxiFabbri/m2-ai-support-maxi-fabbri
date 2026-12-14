"""Permite importar los proveedores desde un mismo lugar."""

from .base import Provider
# Gemini se importa en el router de chat para no exigir su SDK al usar embeddings.
from .nvidia_provider import NvidiaProvider
from .openai_provider import OpenAIProvider

__all__ = ["Provider", "OpenAIProvider", "NvidiaProvider"]
