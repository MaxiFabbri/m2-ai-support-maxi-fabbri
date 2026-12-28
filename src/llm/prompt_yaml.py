"""Lectura y validación compartidas de los prompts YAML."""

import math
from pathlib import Path
from string import Formatter

import yaml


def cargar_prompt_yaml(archivo, *, requiere_contexto=False, requiere_reglas=False, requiere_respuesta=False, campos_requeridos=None):
    """Valida la configuración del prompt y devuelve sus campos completos.

    El armado de los mensajes y el tratamiento del contexto quedan a cargo
    de quien usa el prompt: esta función no recorta ni transforma candidatos.
    requiere_respuesta usa {respuesta} como entrada principal del juez.
    campos_requeridos permite indicar los campos exactos de otros jueces.
    """
    archivo = Path(archivo)
    try:
        datos = yaml.safe_load(archivo.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"No se pudo cargar el prompt {archivo}: {error}") from error
    if not isinstance(datos, dict):
        raise ValueError("El YAML del prompt debe contener un mapa de campos.")

    for campo in ("version", "plantilla"):
        valor = datos.get(campo)
        if not isinstance(valor, str) or not valor.strip():
            raise ValueError(f"El prompt debe incluir {campo} como texto no vacío.")
    reglas = datos.get("reglas")
    if requiere_reglas or reglas is not None:
        if not isinstance(reglas, str) or not reglas.strip():
            raise ValueError("El campo reglas debe ser un texto no vacío.")

    if campos_requeridos is None:
        principal = "respuesta" if requiere_respuesta else "consulta"
        requeridos = {principal}
        permitidos = {principal, "contexto"}
    else:
        requeridos = set(campos_requeridos)
        permitidos = set(requeridos)
    if requiere_contexto:
        requeridos.add("contexto")
        permitidos.add("contexto")
    formato = ", ".join("{" + campo + "}" for campo in sorted(permitidos))
    try:
        campos = {campo for _, campo, _, _ in Formatter().parse(datos["plantilla"]) if campo is not None}
        faltantes = requeridos - campos
        if faltantes:
            raise ValueError("Faltan campos en la plantilla: " + ", ".join(sorted(faltantes)) + ".")
        if campos - permitidos:
            raise ValueError(f"La plantilla solo puede usar {formato}.")
    except ValueError as error:
        raise ValueError(
            f"Plantilla inválida: {error} Usá {formato}, "
            "y duplicá las llaves literales de JSON."
        ) from error

    parametros = datos.get("parameters")
    if not isinstance(parametros, dict):
        raise ValueError("El YAML debe incluir el mapa parameters.")
    for nombre, maximo in (("temperature", 2), ("top_p", 1)):
        valor = parametros.get(nombre)
        if type(valor) not in (int, float) or not math.isfinite(valor) or not 0 <= valor <= maximo:
            raise ValueError(f"parameters.{nombre} debe ser un número entre 0 y {maximo}.")
    limite = parametros.get("max_output_tokens")
    if type(limite) is not int or limite < 1:
        raise ValueError("parameters.max_output_tokens debe ser un entero mayor que cero.")
    return datos
