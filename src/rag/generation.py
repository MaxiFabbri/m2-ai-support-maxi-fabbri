"""Genera respuestas desde una pregunta y chunks, sin realizar búsquedas.

Ejemplo desde la raíz, usando los chunks de un JSONL como contexto:
python -m src.rag.generation "¿Cuántos días de vacaciones tengo?" data/chunks/nubbix_sections.jsonl
"""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from src.compartido.rutas import RAIZ
from src.compartido.config import AppConfig
from src.compartido.datos.archivos_jsonl import cargar_chunks
from src.compartido.errors import ContratoInvalidoError, ErrorAplicacion, RespuestaVaciaError
from src.compartido.llm.call_handler import CallHandler
from src.compartido.llm.prompt_yaml import cargar_prompt_yaml
from src.compartido.llm.router import Router
from src.compartido.schemas import RAGResponse


def crear_router_generacion(config, proveedor=None, modelo=None):
    """Resuelve los valores de RAG; los parámetros tienen prioridad."""
    proveedor = proveedor if proveedor is not None else config.rag.get("PROVIDER", "")
    modelo = modelo if modelo is not None else config.rag.get("MODEL", "")
    if not isinstance(proveedor, str) or not isinstance(modelo, str):
        raise ValueError("RAG.PROVIDER y RAG.MODEL deben ser textos; vacíos usan los valores de M1.")
    router = Router(config, provider=proveedor.strip() or None, model_id=modelo.strip() or None)
    router.stage = "generation"
    return router


def validar_citas(respuesta, chunks, abstencion):
    """Exige citas a IDs recuperados; la abstención exacta no lleva citas.

    Verifica la existencia de la referencia, no el respaldo semántico de la
    afirmación. Ese respaldo se mide con faithfulness en las evaluaciones.
    """
    if respuesta == abstencion:
        return []
    coincidencias = re.findall(r"\[id:([^\]\r\n]+)\]", respuesta)
    if not coincidencias or len(coincidencias) != respuesta.count("[id:"):
        raise ContratoInvalidoError("La respuesta debe incluir citas con el formato [id:ID_DEL_FRAGMENTO].")
    ids = {chunk["id"] for chunk in chunks}
    if any(id_ not in ids for id_ in coincidencias):
        raise ContratoInvalidoError("La respuesta cita un ID que no está entre los chunks recuperados.")
    # Conservamos el orden de aparición y evitamos repetir las citas en el JSON.
    return list(dict.fromkeys(coincidencias))


def preparar_contexto(chunks):
    """Conserva los IDs y textos completos, en el orden recibido.

    Los buscadores usan texto; los JSONL de ingesta usan text.
    """
    if not isinstance(chunks, list):
        raise ValueError("Los chunks deben recibirse como una lista.")
    fragmentos = []
    ids = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Cada chunk debe ser un objeto con ID y texto.")
        id_ = chunk.get("id")
        texto = chunk.get("texto", chunk.get("text"))
        if not isinstance(id_, str) or not id_.strip() or id_ in ids:
            raise ValueError("Los IDs de los chunks deben ser textos no vacíos y no repetirse.")
        if any(caracter in id_ for caracter in "[]\r\n"):
            raise ValueError("Los IDs no pueden contener corchetes ni saltos de línea para poder citarlos.")
        if not isinstance(texto, str) or not texto.strip():
            raise ValueError(f"El chunk {id_} debe tener texto no vacío.")
        ids.add(id_)
        fragmentos.append({"id": id_, "texto": texto})
    return fragmentos


class GeneradorRespuestas:
    """Genera texto citado y ofrece su representación JSON validada."""

    def __init__(self, router, archivo_prompt=None):
        self.router = router
        self.llamadas = CallHandler(router.config)
        raiz = RAIZ
        self.archivo_prompt = raiz / (archivo_prompt or router.config.rag.get("PROMPT_FILE", "prompts/generation_v1.yaml"))
        datos = cargar_prompt_yaml(self.archivo_prompt, requiere_contexto=True, requiere_reglas=True)
        self.version = datos["version"]
        self.abstencion = datos.get("abstencion")
        if not isinstance(self.abstencion, str) or not self.abstencion.strip():
            raise ValueError("El YAML de generación debe incluir abstencion como texto no vacío.")
        self.abstencion = self.abstencion.strip()
        self.reglas = datos["reglas"].strip() + "\n\nFrase de abstención obligatoria:\n" + self.abstencion
        self.plantilla = datos["plantilla"]
        self.parameters = datos["parameters"]
        self.segundos = 0.0

    def generar(self, pregunta, chunks):
        """Conserva la respuesta de texto usada por las evaluaciones."""
        return self.generar_json(pregunta, chunks).respuesta

    def generar_json(self, pregunta, chunks):
        """Devuelve una respuesta validada, lista para serializar como JSON.

        Sin chunks no hay llamada al modelo. La abstención representa falta
        de respaldo documental, no un error de conexión o de configuración.
        El modelo genera texto; Python arma el JSON y verifica sus citas.
        """
        self.segundos = 0.0
        if not isinstance(pregunta, str) or not pregunta.strip():
            raise ValueError("La pregunta no puede estar vacía.")
        fragmentos = preparar_contexto(chunks)
        if not fragmentos:
            return RAGResponse(respuesta=self.abstencion, citas=[], abstencion=True)

        contexto = json.dumps(fragmentos, ensure_ascii=False)
        mensajes = [
            {"role": "system", "content": self.reglas},
            {"role": "user", "content": self.plantilla.format(consulta=pregunta, contexto=contexto)},
        ]
        inicio = perf_counter()
        try:
            # Router.ask usa el proveedor elegido sin exigir SupportResponse.
            # CallHandler conserva la traducción de errores y los reintentos de M1.
            respuesta = self.llamadas.llamar(lambda: self.router.ask(mensajes, self.parameters))
            if not isinstance(respuesta, str) or not respuesta.strip():
                raise RespuestaVaciaError("El modelo no devolvió una respuesta de texto con contenido.")
            respuesta = respuesta.strip()
            citas = validar_citas(respuesta, fragmentos, self.abstencion)
            return RAGResponse(
                respuesta=respuesta, citas=citas, abstencion=respuesta == self.abstencion,
            )
        finally:
            self.segundos = perf_counter() - inicio


def main():
    parser = argparse.ArgumentParser(description="Genera una respuesta desde una pregunta y un JSONL de chunks, sin buscar en Chroma.")
    parser.add_argument("pregunta", help="Pregunta que se responderá usando los chunks entregados.")
    parser.add_argument("archivo", type=Path, help="JSONL de ingesta con los chunks que se enviarán como contexto; se usan todos.")
    parser.add_argument("--provider", choices=["openai", "gemini", "nvidia"], help="Proveedor de chat; por defecto RAG.PROVIDER o LLM_PROVIDERS.")
    parser.add_argument("--model", help="Modelo de chat; reemplaza RAG.MODEL o el MODEL_ID de .env.")
    parser.add_argument("--prompt", type=Path, help="Prompt YAML relativo a la raíz; por defecto RAG.PROMPT_FILE.")
    args = parser.parse_args()
    if not args.pregunta.strip():
        parser.error("La pregunta no puede estar vacía.")
    if args.model is not None and not args.model.strip():
        parser.error("model debe tener contenido.")
    raiz = RAIZ

    try:
        chunks = cargar_chunks(raiz / args.archivo)
        load_dotenv(raiz / ".env")
        config = AppConfig(raiz / "config/config.toml")
        router = crear_router_generacion(config, args.provider, args.model)
        generador = GeneradorRespuestas(router, args.prompt)
        print(f"Proveedor de chat: {router.primary} | Chunks de contexto: {len(chunks)}")
        print(f"Prompt: {generador.archivo_prompt.name} | Versión: {generador.version}")
        respuesta = generador.generar(args.pregunta, chunks)
        print(f"\n{respuesta}")
    except (OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
