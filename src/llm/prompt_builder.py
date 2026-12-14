from html import escape
from pathlib import Path
from string import Formatter

import yaml

from src.errors import ConsultaInvalidaError
from src.guardrails.sanitizer import sanitize_user


class PromptBuilder:
    """Prepara el prompt a partir del YAML y la consulta del usuario."""

    def __init__(self, prompt: str, prompt_path: Path):
        self.prompt = prompt
        self.prompt_path = Path(prompt_path)
        self._validar_consulta()
        datos = self._leer_yaml()
        self.version = datos.get("version")
        self.template = datos.get("plantilla")
        self.rules = datos.get("reglas")
        if self.rules is not None and (not isinstance(self.rules, str) or not self.rules.strip()):
            raise ValueError("El campo reglas debe ser un texto no vacío.")
        self.parameters = datos.get("parameters")
        self._validar_plantilla()
        self._validar_parametros()

    def _validar_consulta(self) -> None:
        if not self.prompt.strip():
            raise ConsultaInvalidaError("El mensaje del usuario no puede estar vacío.")
        if not sanitize_user(self.prompt):
            raise ConsultaInvalidaError("Consulta bloqueada: contiene un patrón no permitido o datos personales.")

    def _leer_yaml(self) -> dict:
        try:
            contenido = self.prompt_path.read_text(encoding="utf-8-sig")
            datos = yaml.safe_load(contenido)
        except (OSError, yaml.YAMLError) as error:
            raise ValueError(f"No se pudo cargar el prompt {self.prompt_path}: {error}") from error
        if not isinstance(datos, dict):
            raise ValueError("El YAML del prompt debe contener un mapa de campos.")
        return datos

    def _validar_plantilla(self) -> None:
        if not isinstance(self.template, str) or not self.template.strip():
            raise ValueError("El YAML debe incluir una plantilla de texto no vacía.")

    def _validar_parametros(self) -> None:
        if not isinstance(self.parameters, dict):
            raise ValueError("El YAML debe incluir el mapa parameters.")
        self._validar_muestreo()
        self._validar_limite_tokens()

    def _validar_muestreo(self) -> None:
        for nombre, minimo, maximo in (("temperature", 0, 2), ("top_p", 0, 1)):
            valor = self.parameters.get(nombre)
            if type(valor) not in (int, float) or not minimo <= valor <= maximo:
                raise ValueError(f"parameters.{nombre} debe ser un número entre {minimo} y {maximo}.")

    def _validar_limite_tokens(self) -> None:
        limite = self.parameters.get("max_output_tokens")
        if type(limite) is not int or limite < 1:
            raise ValueError("parameters.max_output_tokens debe ser un entero mayor que cero.")

    def _validar_variables(self) -> None:
        try:
            campos = []
            for _, campo, _, _ in Formatter().parse(self.template):
                if campo is not None:
                    campos.append(campo)
            if "consulta" not in campos:
                raise ValueError("La plantilla debe incluir {consulta}.")
            for campo in campos:
                if campo not in ("consulta", "contexto"):
                    raise ValueError("La plantilla solo puede usar {consulta} y {contexto}.")
        except ValueError as error:
            raise ValueError(
                f"Plantilla inválida: {error} Usá {{consulta}} y {{contexto}}, "
                "y duplicá las llaves literales de JSON."
            ) from error

    def build_prompt(self, ctx: list[str] | None = None) -> str:
        """Completa la plantilla del YAML con la consulta y el contexto validados."""
        self._validar_variables()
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
