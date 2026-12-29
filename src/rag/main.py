"""Flujo de M1, pendiente de adaptar a RAG. Ejecutar: python -m src.rag.main."""

from time import perf_counter

from dotenv import load_dotenv

from src.compartido.rutas import RAIZ
from src.rag.cli import SupportCLI
from src.compartido.config import AppConfig
from src.compartido.errors import ErrorAplicacion
from src.compartido.guardrails.input_moderation import moderation_middleware
from src.compartido.guardrails.moderation_policy import load_thresholds
from src.compartido.guardrails.output_moderation import OutputModerator
from src.compartido.llm.prompt_builder import PromptBuilder
from src.compartido.registros.query_log import QueryLog
from src.compartido.registros.metrics_log import MetricsLog
from src.compartido.llm.router import Router


class SupportFlow:
    """Separa las etapas de una consulta usando los componentes existentes."""

    def __init__(self):
        self.cli = SupportCLI()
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
        self.config = AppConfig(self.project_dir / "config" / "config.toml", prompt_path=args.prompt)
        self.metrics.prices = self.config.llm_prices
        self.query_log.path = self.config.log_path
        load_dotenv(self.project_dir / ".env")
        self.thresholds = load_thresholds()

    def guardrail_entrada(self) -> None:
        """Sanitiza y modera la consulta antes de preparar el prompt."""
        moderation_middleware(
            self.consulta, self.thresholds, query_log=self.query_log,
            config=self.config, metrics=self.metrics,
        )
        if self.solo_moderacion:
            self.query_log.approve()

    def consultar_modelo(self) -> None:
        """Prepara el prompt y obtiene una respuesta validada de la LLM principal."""
        self.query_log.set_stage("configuracion")
        builder = PromptBuilder(self.consulta, self.config.prompt_path)
        messages = builder.build_messages()
        self.router = Router(self.config)
        self.router.metrics = self.metrics
        self.query_log.set_stage("falla_modelo")
        self.response = self.router.obtener_respuesta_validada(
            messages, builder.parameters, query_log=self.query_log,
        )

    def guardrail_salida(self) -> None:
        """Sanitiza y modera answer y actions antes de aprobar la respuesta."""
        output_text = "\n".join([self.response.answer] + self.response.actions)
        moderator = OutputModerator(self.config, self.router, self.metrics)
        moderator.moderate(output_text, self.thresholds, query_log=self.query_log)
        self.query_log.approve(self.response)

    def mostrar_resultados(self) -> None:
        """Muestra el JSON aprobado cuando se ejecutó el flujo completo."""
        if self.response is None:
            return
        self.cli.show_response(self.response.model_dump_json(), self.router.obtener_usage())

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
        """Guarda la consulta, muestra el resultado y cierra sus métricas."""
        if self.query_log is None:
            return  # --help y errores de argumentos no llegaron a crear una consulta.
        try:
            self.guardar_log()
            if self.metrics.status == "success":
                self.mostrar_resultados()
        except Exception as error:
            self.mostrar_error(error)
        finally:
            self.guardar_metricas(started)

    def guardar_metricas(self, started: float) -> None:
        """Cierra el tiempo total y agrega las métricas al archivo."""
        if self.metrics.status == "pending":
            self.metrics.status = "error"
            self.metrics.error_type = "InterruptedError"
        # Incluye la impresión del resultado y las esperas, no la escritura
        # de este mismo registro ni el arranque de Python y sus imports.
        self.metrics.latency_s = round(perf_counter() - started, 6)
        try:
            self.metrics.save()
        except (OSError, ValueError, TypeError) as error:
            self.cli.show_error(error, detail="No se pudo guardar el log de métricas.")


def main() -> None:
    """Coordina los pasos para responder una consulta desde la terminal."""
    started = perf_counter()
    flow = SupportFlow()
    try:
        flow.recolectar_datos()
        flow.guardrail_entrada()
        if not flow.solo_moderacion:
            flow.consultar_modelo()
            flow.guardrail_salida()
        flow.metrics.status = "success"
    except Exception as error:
        flow.mostrar_error(error)
    finally:
        flow.finalizar(started)


if __name__ == "__main__":
    main()
