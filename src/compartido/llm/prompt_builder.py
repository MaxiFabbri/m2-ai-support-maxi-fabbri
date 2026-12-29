from html import escape
from pathlib import Path

from src.compartido.errors import ConsultaInvalidaError
from src.compartido.guardrails.sanitizer import sanitize_user
from src.compartido.llm.prompt_yaml import cargar_prompt_yaml


class PromptBuilder:
    """Prepara el prompt a partir del YAML y la consulta del usuario."""

    def __init__(self, prompt: str, prompt_path: Path):
        self.prompt = prompt
        self.prompt_path = Path(prompt_path)
        self._validar_consulta()
        datos = cargar_prompt_yaml(self.prompt_path)
        self.version = datos["version"]
        self.template = datos["plantilla"]
        self.rules = datos.get("reglas")
        self.parameters = datos["parameters"]

    def _validar_consulta(self) -> None:
        if not self.prompt.strip():
            raise ConsultaInvalidaError("El mensaje del usuario no puede estar vacío.")
        if not sanitize_user(self.prompt):
            raise ConsultaInvalidaError("Consulta bloqueada: contiene un patrón no permitido o datos personales.")

    def build_prompt(self, ctx: list[str] | None = None) -> str:
        """Completa la plantilla del YAML con la consulta y el contexto validados."""
        safe_ctx = [c.strip()[:1000] for c in (ctx or [])[:3]]
        if any(not sanitize_user(c) for c in safe_ctx):
            raise ConsultaInvalidaError("Consulta bloqueada: el contexto contiene un patrón no permitido o datos personales.")

        try:
            # Escapar <, > y & evita que la entrada agregue etiquetas de estructura.
            return self.template.format(
                consulta=escape(self.prompt.strip(), quote=False),
                contexto="\n---\n".join(escape(c, quote=False) for c in safe_ctx),
            ).strip()
        except (KeyError, ValueError, IndexError) as error:
            raise ValueError(f"Plantilla inválida: {error}") from error

    def build_messages(self, ctx: list[str] | None = None) -> list[dict[str, str]]:
        messages = []
        if self.rules is not None:
            messages.append({"role": "system", "content": self.rules.strip()})
        messages.append({"role": "user", "content": self.build_prompt(ctx)})
        return messages
