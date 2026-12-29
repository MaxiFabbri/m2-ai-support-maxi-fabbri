"""CLI RAG configurable. Ejecutar: python -m src.rag \"¿Cómo activo MFA?\"."""

import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from src.compartido.rutas import RAIZ
from src.rag.cli import RAGCLI
from src.rag.busqueda.buscar import buscar
from src.rag.generation import GeneradorRespuestas, crear_router_generacion
from src.compartido.config import AppConfig
from src.compartido.datos.chroma_db import abrir_coleccion
from src.compartido.errors import ErrorAplicacion
from src.compartido.guardrails.input_moderation import moderation_middleware
from src.compartido.guardrails.moderation_policy import load_thresholds
from src.compartido.guardrails.output_moderation import OutputModerator
from src.compartido.registros.query_log import QueryLog
from src.compartido.registros.metrics_log import MetricsLog


class RAGFlow:
    """Coordina configuración, controles de M1, búsqueda y generación RAG."""

    def __init__(self):
        self.cli = RAGCLI()
        self.project_dir = RAIZ
        self.query_log = None
        self.response = None
        self.metrics = MetricsLog()

    def recolectar_datos(self) -> None:
        """Recibe la consulta y carga la configuración necesaria para ejecutarla."""
        args = self.cli.read_arguments()
        self.consulta = args.consulta
        self.solo_moderacion = args.solo_moderacion
        self.query_log = QueryLog(
            self.consulta, self.project_dir / "data" / "logs" / "queries.jsonl",
            only_moderation=self.solo_moderacion,
        )
        self.query_log.set_stage("configuracion")
        self.config = AppConfig(self.project_dir / "config" / "config.toml")
        self.metrics.prices = self.config.llm_prices
        self.query_log.path = self.config.log_path
        load_dotenv(self.project_dir / ".env")
        self.thresholds = load_thresholds()
        if not self.solo_moderacion:
            self.configurar_rag(args)

    def configurar_rag(self, args) -> None:
        """Resuelve parámetros sobre los valores predeterminados de config.toml."""
        opciones = self.config.rag
        self.buscador = args.buscador if args.buscador is not None else opciones.get("BUSCADOR", "hibrida")
        self.nombre_coleccion = args.collection if args.collection is not None else opciones.get("COLECCION", "nubbix_openai_sections")
        self.k = args.k if args.k is not None else opciones.get("TOP_K", 5)
        self.candidatos = args.candidatos if args.candidatos is not None else opciones.get("CANDIDATOS", 20)
        self.constante = args.rrf_constant if args.rrf_constant is not None else opciones.get("RRF_CONSTANT", 60)
        if self.buscador not in ("hibrida", "vectorial", "bm25"):
            raise ValueError("RAG.BUSCADOR debe ser hibrida, vectorial o bm25.")
        if not isinstance(self.nombre_coleccion, str) or not self.nombre_coleccion.strip():
            raise ValueError("Indicá una colección en RAG.COLECCION o con --collection.")
        self.nombre_coleccion = self.nombre_coleccion.strip()
        for nombre, valor in (("TOP_K", self.k), ("CANDIDATOS", self.candidatos), ("RRF_CONSTANT", self.constante)):
            if type(valor) is not int or valor <= 0:
                raise ValueError(f"RAG.{nombre} debe ser un entero mayor que cero.")
        if self.buscador == "hibrida" and self.candidatos < self.k:
            raise ValueError("En la búsqueda híbrida, candidatos debe ser mayor o igual que k.")
        directorio = args.db_path if args.db_path is not None else opciones.get("DB_PATH", "data/chroma")
        self.directorio_chroma = self.project_dir / Path(directorio)
        self.router = crear_router_generacion(self.config, args.provider, args.model)
        self.router.metrics = self.metrics
        self.generador = GeneradorRespuestas(self.router, args.prompt)

    def guardrail_entrada(self) -> None:
        """Sanitiza y modera la consulta antes de preparar el prompt."""
        moderation_middleware(
            self.consulta, self.thresholds, query_log=self.query_log,
            config=self.config, metrics=self.metrics,
        )
        if self.solo_moderacion:
            self.query_log.approve()

    def consultar_modelo(self) -> None:
        """Recupera chunks y genera con exactamente ese contexto y sus IDs."""
        self.query_log.set_stage("busqueda")
        self.coleccion = abrir_coleccion(self.nombre_coleccion, self.directorio_chroma)
        self.chunks = buscar(
            self.consulta, self.coleccion, metodo=self.buscador, k=self.k,
            candidatos=self.candidatos, constante=self.constante,
        )
        self.query_log.set_stage("generacion")
        self.response = self.generador.generar_json(self.consulta, self.chunks)
        adaptador = self.router.adapters[self.router.primary]
        self.modelo = adaptador.model or adaptador.model_override or os.getenv(f"{self.router.primary.upper()}_MODEL_ID", "").strip() or None
        self.query_log.record_support_model(self.router.primary, self.modelo)

    def guardrail_salida(self) -> None:
        """Conserva la moderación de M1 sobre el texto generado con sus citas."""
        output_text = self.response.respuesta
        moderator = OutputModerator(self.config, self.router, self.metrics)
        moderator.moderate(output_text, self.thresholds, query_log=self.query_log)
        self.query_log.approve_rag(self.response)

    def preparar_resultado(self) -> dict:
        """Incluye las opciones utilizadas para poder comparar configuraciones."""
        if self.solo_moderacion:
            return {"solo_moderacion": True, "accion": self.query_log.action}
        resultado = self.response.model_dump()
        metadatos = self.coleccion.metadata or {}
        resultado["configuracion"] = {
            "buscador": self.buscador, "coleccion": self.coleccion.name, "top_k": self.k,
            "proveedor": self.router.primary, "modelo": self.modelo,
            "modelo_embeddings": metadatos.get("modelo"),
            "embedding_config": json.loads(metadatos.get("embedding_config", "{}")),
            "prompt": self.generador.archivo_prompt.name, "version_prompt": self.generador.version,
        }
        if self.buscador == "hibrida":
            resultado["configuracion"].update({"candidatos": self.candidatos, "rrf_constant": self.constante})
        return resultado

    def mostrar_error(self, error: Exception) -> None:
        """Registra el fallo y muestra el error tipado con el mensaje apropiado."""
        self.metrics.status = "error"
        self.metrics.error_type = type(error).__name__
        if self.query_log is not None:
            self.query_log.reject(error)
        if isinstance(error, (ErrorAplicacion, ValueError, RuntimeError)):
            self.cli.show_error(error)
        else:
            self.cli.show_error(error, detail="No se pudo completar la consulta.")

    def guardar_log(self) -> None:
        """Intenta guardar el log tanto para consultas aprobadas como rechazadas."""
        if self.query_log is None:
            return
        try:
            self.query_log.save()
        except (OSError, ValueError, TypeError) as error:
            self.metrics.status = "error"
            self.metrics.error_type = type(error).__name__
            self.cli.show_error(error, detail="No se pudo guardar el log de la consulta.")

    def finalizar(self, started: float) -> None:
        """Guarda la consulta y cierra sus métricas antes de mostrar el JSON."""
        if self.query_log is None:
            return  # --help y errores de argumentos no llegaron a crear una consulta.
        try:
            self.guardar_log()
        except Exception as error:
            self.mostrar_error(error)
        finally:
            self.guardar_metricas(started)

    def guardar_metricas(self, started: float) -> None:
        """Cierra el tiempo total y agrega las métricas al archivo."""
        if self.metrics.status == "pending":
            self.metrics.status = "error"
            self.metrics.error_type = "InterruptedError"
        # Incluye el flujo y sus esperas, no la impresión del JSON ni la
        # escritura de este mismo registro ni el arranque de Python.
        self.metrics.latency_s = round(perf_counter() - started, 6)
        try:
            self.metrics.save()
        except (OSError, ValueError, TypeError) as error:
            self.cli.show_error(error, detail="No se pudo guardar el log de métricas.")


def main() -> None:
    """Coordina los pasos para responder una consulta desde la terminal."""
    started = perf_counter()
    flow = RAGFlow()
    resultado = None
    try:
        # Los mensajes de progreso de los buscadores van a stderr. stdout
        # queda reservado al único JSON aprobado, para poder redirigirlo.
        with redirect_stdout(sys.stderr):
            flow.recolectar_datos()
            flow.guardrail_entrada()
            if not flow.solo_moderacion:
                flow.consultar_modelo()
                flow.guardrail_salida()
            resultado = flow.preparar_resultado()
            flow.metrics.status = "success"
    except Exception as error:
        flow.mostrar_error(error)
    finally:
        with redirect_stdout(sys.stderr):
            flow.finalizar(started)
    if flow.metrics.status == "success" and resultado is not None:
        flow.cli.show_response(resultado)


if __name__ == "__main__":
    main()
