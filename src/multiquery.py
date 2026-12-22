"""Genera consultas alternativas con M1 y fusiona sus búsquedas mediante RRF."""

from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from src.buscar_bm25 import buscar_bm25
from src.buscar_chroma import buscar_por_vector, generar_vectores_preguntas
from src.buscar_hibrida import combinar_resultados
from src.errors import ErrorAplicacion
from src.llm.call_handler import CallHandler
from src.llm.prompt_builder import PromptBuilder
from src.rrf import fusion_rrf
from src.schemas import MultiQueryResponse


class MultiQueryGenerator:
    def __init__(self, router, archivo_prompt):
        self.router = router
        self.llamadas = CallHandler(router.config)
        self.archivo_prompt = Path(archivo_prompt)
        self.version = None
        self.aplicado = False
        self.motivo_fallback = None
        self.segundos = 0.0

    def generar_consultas(self, pregunta):
        """Devuelve siempre la original primero y hasta tres variantes únicas."""
        self.version = None
        self.aplicado = False
        self.motivo_fallback = None
        self.segundos = 0.0
        if not isinstance(pregunta, str) or not pregunta.strip():
            raise ValueError("La pregunta no puede estar vacía.")
        inicio = perf_counter()
        try:
            builder = PromptBuilder(pregunta, self.archivo_prompt)
            if not isinstance(builder.version, str) or not builder.version.strip():
                raise ValueError("El prompt debe indicar version como texto no vacío.")
            self.version = builder.version
            mensajes = builder.build_messages()
            respuesta = self.llamadas.llamar(lambda: self.router.ask(mensajes, builder.parameters))
            variantes = MultiQueryResponse.model_validate_json(respuesta).consultas

            consultas = [pregunta]
            vistas = {" ".join(pregunta.split()).casefold()}
            for variante in variantes:
                clave = " ".join(variante.split()).casefold()
                if clave not in vistas:
                    vistas.add(clave)
                    consultas.append(variante)
            self.aplicado = len(consultas) > 1
            if not self.aplicado:
                self.motivo_fallback = "El modelo no generó variantes diferentes de la pregunta original."
            return consultas
        except ValidationError:
            self.motivo_fallback = "La respuesta no cumple el contrato: consultas debe contener entre uno y tres textos no vacíos, sin campos adicionales."
            return [pregunta]
        except (ErrorAplicacion, OSError, ValueError, TypeError) as error:
            self.motivo_fallback = str(error)
            return [pregunta]
        finally:
            self.segundos = perf_counter() - inicio


def buscar_multiquery(consultas, coleccion, k=5, candidatos=20, constante=60, where=None):
    """Busca cada consulta con la híbrida y fusiona los rankings por sus IDs.

    consultas proviene de generar_consultas: original seguida de variantes.
    """
    if not isinstance(consultas, list) or not 1 <= len(consultas) <= 4 or any(
        not isinstance(texto, str) or not texto.strip() for texto in consultas
    ):
        raise ValueError("Se requiere la pregunta original y hasta tres variantes con contenido.")
    claves = [" ".join(texto.split()).casefold() for texto in consultas]
    if len(set(claves)) != len(claves):
        raise ValueError("Las consultas no deben repetirse.")
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un entero mayor que cero.")
    if type(candidatos) is not int or candidatos < k:
        raise ValueError("candidatos debe ser un entero mayor o igual que k.")
    if type(constante) is not int or constante < 1:
        raise ValueError("La constante RRF debe ser un entero mayor o igual que 1.")
    if coleccion.count() == 0:
        raise ValueError("La colección está vacía. Cargá primero un índice NPZ.")
    metadatos = coleccion.metadata or {}
    dimension = metadatos.get("dimension")
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("La colección no indica la dimensión de los embeddings.")

    # Un solo lote usa el proveedor, modelo y ventana de la colección.
    vectores = generar_vectores_preguntas(consultas, metadatos)
    if len(vectores) != len(consultas):
        raise ValueError("Se debe generar un embedding por consulta.")
    resultados_por_consulta = []
    for texto, vector in zip(consultas, vectores):
        bm25 = buscar_bm25(texto, coleccion, k=candidatos, where=where)
        vectorial = buscar_por_vector(vector, coleccion, k=candidatos, where=where)
        # Es la misma fusión que utiliza buscar_hibrida, reutilizando el vector.
        resultados_por_consulta.append(combinar_resultados(bm25, vectorial, k=candidatos, constante=constante))

    rankings = [[chunk["id"] for chunk in resultados] for resultados in resultados_por_consulta]
    fusion = fusion_rrf(rankings, constante=constante)
    chunks = {chunk["id"]: chunk for resultados in resultados_por_consulta for chunk in resultados}
    posiciones = [
        {id_: posicion for posicion, id_ in enumerate(ranking, start=1)}
        for ranking in rankings
    ]
    return [
        {
            "id": id_, "texto": chunks[id_]["texto"], "metadatos": chunks[id_]["metadatos"],
            "puntaje_rrf_multiquery": puntaje,
            "posiciones_consultas": [ranking.get(id_) for ranking in posiciones],
        }
        for id_, puntaje in fusion[:k]
    ]
