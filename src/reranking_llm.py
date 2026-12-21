"""Re-ranking con proveedores de M1 y un prompt YAML independiente."""

import json
import math
from pathlib import Path
from string import Formatter
from time import perf_counter

from src.errors import ErrorAplicacion


class ReRankerLLM:
    def __init__(self, router, archivo_prompt):
        import yaml
        from src.llm.call_handler import CallHandler

        self.router = router
        self.llamadas = CallHandler(router.config)
        self.archivo_prompt = Path(archivo_prompt)
        try:
            datos = yaml.safe_load(self.archivo_prompt.read_text(encoding="utf-8-sig"))
        except yaml.YAMLError as error:
            raise ValueError(f"El prompt {self.archivo_prompt.name} no contiene YAML válido.") from error
        if not isinstance(datos, dict):
            raise ValueError("El YAML del prompt debe contener un mapa de campos.")
        self.version = datos.get("version")
        self.reglas = datos.get("reglas")
        self.plantilla = datos.get("plantilla")
        self.parameters = datos.get("parameters")
        if any(not isinstance(valor, str) or not valor.strip() for valor in (self.version, self.reglas, self.plantilla)):
            raise ValueError("El prompt debe incluir version, reglas y plantilla como textos no vacíos.")
        campos = {campo for _, campo, _, _ in Formatter().parse(self.plantilla) if campo is not None}
        if campos != {"consulta", "contexto"}:
            raise ValueError("La plantilla debe usar únicamente {consulta} y {contexto}; duplicá las llaves literales de JSON.")
        if not isinstance(self.parameters, dict):
            raise ValueError("El prompt debe incluir el mapa parameters.")
        for nombre, maximo in (("temperature", 2), ("top_p", 1)):
            valor = self.parameters.get(nombre)
            if type(valor) not in (int, float) or not 0 <= valor <= maximo or not math.isfinite(valor):
                raise ValueError(f"parameters.{nombre} debe ser un número entre 0 y {maximo}.")
        limite = self.parameters.get("max_output_tokens")
        if type(limite) is not int or limite < 1:
            raise ValueError("parameters.max_output_tokens debe ser un entero mayor que cero.")
        self.aplicado = False
        self.motivo_fallback = None
        self.segundos = 0.0

    def reordenar(self, pregunta, candidatos, k=5):
        """Reordena solo si obtiene un puntaje válido por cada candidato."""
        self.aplicado = False
        self.motivo_fallback = None
        self.segundos = 0.0
        if not isinstance(pregunta, str) or not pregunta.strip():
            raise ValueError("La pregunta no puede estar vacía.")
        if type(k) is not int or k <= 0:
            raise ValueError("k debe ser un entero mayor que cero.")
        if not candidatos:
            return []
        if any(not isinstance(chunk.get("texto"), str) or not chunk["texto"].strip() for chunk in candidatos):
            raise ValueError("Cada candidato debe tener un campo texto con contenido.")

        # Se envían todos los candidatos completos, sin el recorte de contexto
        # del prompt de soporte de M1. Sus textos y metadatos se conservan.
        contexto = json.dumps([
            {"posicion": numero, "id": chunk["id"], "texto": chunk["texto"]}
            for numero, chunk in enumerate(candidatos, start=1)
        ], ensure_ascii=False)
        mensajes = [
            {"role": "system", "content": self.reglas},
            {"role": "user", "content": self.plantilla.format(consulta=pregunta, contexto=contexto)},
        ]
        inicio = perf_counter()
        try:
            # Router.ask reutiliza el proveedor elegido, sin aplicar el contrato
            # SupportResponse. CallHandler conserva los reintentos de M1.
            respuesta = self.llamadas.llamar(lambda: self.router.ask(mensajes, self.parameters))
            datos = json.loads(respuesta)
            if not isinstance(datos, dict) or set(datos) != {"puntajes"}:
                raise ValueError("La respuesta debe contener únicamente el campo puntajes.")
            puntajes = datos["puntajes"]
            if not isinstance(puntajes, list) or len(puntajes) != len(candidatos):
                raise ValueError("La respuesta debe incluir exactamente un puntaje por candidato.")
            if any(type(valor) not in (int, float) or not 0 <= valor <= 10 or not math.isfinite(valor) for valor in puntajes):
                raise ValueError("Todos los puntajes deben ser números finitos entre 0 y 10.")
        except (ErrorAplicacion, ValueError, TypeError) as error:
            # No usamos respuestas parciales ni mostramos el texto del modelo.
            self.motivo_fallback = str(error)
            puntajes = None
        finally:
            self.segundos = perf_counter() - inicio

        if puntajes is None:
            orden = range(min(k, len(candidatos)))
        else:
            self.aplicado = True
            # sorted es estable: los empates conservan el orden híbrido.
            orden = sorted(range(len(candidatos)), key=lambda i: -puntajes[i])[:k]
        return [
            {
                **candidatos[i],
                "puntaje_rerank": float(puntajes[i]) if puntajes is not None else None,
                "posicion_original": i + 1,
                "prompt_rerank": self.archivo_prompt.name,
                "version_prompt_rerank": self.version,
            }
            for i in orden
        ]
