"""Evalúa retrieval, respuestas y rechazo fuera de base, sin exportar archivos.

Ejemplo desde la raíz:
python -m evals.runner --collection nubbix_openai_sections
"""

import argparse
import json
import os
from pathlib import Path

from chromadb.errors import ChromaError
from dotenv import load_dotenv
from openai import OpenAIError

from src.compartido.rutas import RAIZ
from src.rag.busqueda.buscar_bm25 import buscar_bm25_preparado, preparar_bm25
from src.rag.busqueda.buscar_chroma import buscar_vectorial
from src.rag.busqueda.buscar_hibrida import combinar_resultados
from src.compartido.config import AppConfig
from src.compartido.datos.chroma_db import abrir_coleccion
from src.compartido.errors import ErrorAplicacion, MuestraInvalidaError
from src.evaluacion.faithfulness import JuezFaithfulness, resumir_faithfulness
from src.evaluacion.metricas_retrieval import metricas, resumir_metricas, validar_evidencia
from src.evaluacion.metricas_rechazo import resumir_rechazo
from src.evaluacion.relevancia_correctitud import (
    JuezRelevanciaCorrectitud, resumir_relevancia_correctitud,
)
from src.rag.generation import GeneradorRespuestas, crear_router_generacion
from src.compartido.llm.router import Router


# Las columnas se definen aquí; los cálculos quedan en los módulos de métricas.
INDICADORES = (
    ("precision", "Precision@k", ".1%", "Chunks con alguna evidencia, dividido por k. Las posiciones faltantes no suman aciertos."),
    ("recall", "Recall@k", ".1%", "Proporción de grupos de evidencia cubiertos por los chunks recuperados."),
    ("hit", "Hit@k", ".1%", "Proporción de preguntas con al menos una evidencia encontrada."),
    ("mrr", "MRR@k", ".3f", "Promedio del inverso de la posición del primer chunk con evidencia; sin acierto vale 0."),
)
INDICADORES_GENERACION = (
    ("faithfulness", "Faithfulness@k", ".1%", "Promedio por respuesta de la proporción de afirmaciones respaldadas, solo entre casos evaluables."),
    ("evaluables", "Evaluables", "d", "Respuestas con un puntaje válido, incluido cero."),
    ("no_evaluables", "No evaluables", "d", "Respuestas sin afirmaciones verificables; no participan del promedio."),
    ("errores", "Errores", "d", "Fallos de generación o del juez, incluidos los de formato; se cuentan por separado y no participan del promedio."),
)
INDICADORES_CALIDAD = (
    ("relevancia", "Relevancia@k", ".2f", "Promedio de 1 a 5 de cuánto responde la respuesta a la pregunta."),
    ("correctitud", "Correctitud@k", ".2f", "Promedio de 1 a 5 de la concordancia con la respuesta de referencia del golden."),
    ("evaluables", "Evaluables", "d", "Casos con ambos puntajes válidos, incluidas las abstenciones evaluadas."),
    ("errores", "Errores", "d", "Fallos de generación o del juez de relevancia/correctitud; se excluyen de sus promedios."),
)
INDICADORES_RECHAZO = (
    ("rechazo", "Rechazo@k", ".1%", "Preguntas fuera de base: rechazos correctos dividido por generaciones evaluables."),
    ("rechazos_correctos", "Correctos", "d", "Respuestas fuera de base que coinciden con la frase exacta de abstención del prompt."),
    ("evaluables", "Evaluables", "d", "Preguntas fuera de base con generación válida, aunque falle alguno de los jueces."),
    ("errores", "Errores", "d", "Fallos de generación, incluidas citas inválidas; no cuentan como rechazo y se excluyen del porcentaje."),
)


def cargar_golden(archivo):
    """Lee el formato del golden; cada grupo de evidencia contiene frases alternativas."""
    consultas = []
    ids = set()
    with Path(archivo).open(encoding="utf-8-sig") as entrada:
        for numero, linea in enumerate(entrada, start=1):
            if not linea.strip():
                continue
            try:
                consulta = json.loads(linea)
            except json.JSONDecodeError as error:
                raise ValueError(f"JSON inválido en la línea {numero} del golden.") from error
            if not isinstance(consulta, dict) or any(
                not isinstance(consulta.get(campo), str) or not consulta[campo].strip()
                for campo in ("id", "tipo", "pregunta", "respuesta_referencia")
            ):
                raise ValueError(f"La línea {numero} debe tener id, tipo, pregunta y respuesta_referencia con contenido.")
            if consulta["id"] in ids:
                raise ValueError(f"ID repetido en el golden: {consulta['id']}.")
            fuera_de_base = consulta.get("fuera_de_base")
            if type(fuera_de_base) is not bool:
                raise ValueError(f"fuera_de_base de {consulta['id']} debe ser true o false.")
            hechos = consulta.get("hechos_clave")
            if not isinstance(hechos, list) or any(
                not isinstance(hecho, str) or not hecho.strip() for hecho in hechos
            ) or (not fuera_de_base and not hechos):
                raise ValueError(f"hechos_clave de {consulta['id']} debe ser una lista de textos; solo puede estar vacía fuera de base.")
            hard_negative = consulta.get("hard_negative")
            if not isinstance(hard_negative, str) or (
                consulta["tipo"] == "hard_negative" and not hard_negative.strip()
            ):
                raise ValueError(f"hard_negative de {consulta['id']} debe ser un texto con contenido para ese tipo de caso.")
            if fuera_de_base:
                if consulta.get("evidencia") != []:
                    raise ValueError(f"La evidencia de {consulta['id']} debe estar vacía por ser fuera de base.")
            else:
                try:
                    validar_evidencia(consulta.get("evidencia"))
                except ValueError as error:
                    raise ValueError(f"Evidencia inválida en {consulta['id']}: {error}") from error
            ids.add(consulta["id"])
            consultas.append(consulta)
    if not consultas:
        raise ValueError("El golden no contiene consultas.")
    return consultas


def generar_y_evaluar(pregunta, chunks, referencia, generador, juez, juez_calidad, *, muestra):
    """Genera una vez e invalida la muestra si falla cualquiera de los jueces.

    Faithfulness sin afirmaciones es una respuesta válida del juez y puede
    conservar faithfulness=None sin interrumpir la evaluación.
    """
    resultado = {
        "estado": "invalida",
        "respuesta": None, "abstencion": None, "faithfulness": None,
        "afirmaciones": [], "motivo": None,
        "relevancia": None, "correctitud": None,
        "error_generacion": None, "error_faithfulness": None,
        "error_relevancia_correctitud": None,
    }
    try:
        respuesta = generador.generar_json(pregunta, chunks)
        resultado["respuesta"] = respuesta.respuesta
        resultado["abstencion"] = respuesta.abstencion
    except ErrorAplicacion as error:
        resultado["error_generacion"] = f"Generación: {error}"
        return resultado

    try:
        resultado.update(juez.evaluar(chunks, resultado["respuesta"]))
    except Exception as error:
        motivo = str(error) if isinstance(error, ErrorAplicacion) else f"Error inesperado ({type(error).__name__})."
        resultado["error_faithfulness"] = f"Juez de faithfulness: {motivo}"
        raise MuestraInvalidaError({**muestra, **resultado}, "faithfulness", motivo) from error

    try:
        resultado.update(juez_calidad.evaluar(pregunta, resultado["respuesta"], referencia))
    except Exception as error:
        motivo = str(error) if isinstance(error, ErrorAplicacion) else f"Error inesperado ({type(error).__name__})."
        resultado["error_relevancia_correctitud"] = f"Juez de relevancia/correctitud: {motivo}"
        raise MuestraInvalidaError({**muestra, **resultado}, "relevancia/correctitud", motivo) from error
    resultado["estado"] = "valida"
    return resultado


def evaluar_golden(
    consultas, coleccion, valores_k=(3, 5), candidatos=20, constante=60,
    where=None, *, generador, juez, juez_calidad,
):
    """Prepara BM25 una vez y reutiliza los rankings para todos los k.

    where aplica el mismo prefiltro a BM25 y a la búsqueda vectorial.
    Las preguntas con fuera_de_base=true solo se excluyen de retrieval.
    Cada combinación de pregunta, buscador y k genera una sola respuesta.
    Faithfulness recibe sus chunks; relevancia/correctitud recibe la pregunta
    y la referencia del golden. Los dos jueces usan la misma respuesta, sin caché.
    Un fallo de juez invalida la muestra e interrumpe toda la corrida.
    """
    if not consultas:
        raise ValueError("El golden no contiene consultas para evaluar.")
    if not valores_k or any(type(k) is not int or k <= 0 for k in valores_k):
        raise ValueError("Los valores de k deben ser enteros mayores que cero.")
    valores_k = sorted(set(valores_k))
    if type(candidatos) is not int or candidatos < max(valores_k):
        raise ValueError("candidatos debe ser un entero mayor o igual que el mayor k.")
    if type(constante) is not int or constante < 1:
        raise ValueError("La constante RRF debe ser un entero mayor o igual que 1.")

    preparado_bm25 = preparar_bm25(coleccion, where=where)
    evaluaciones = []
    for numero, consulta in enumerate(consultas, start=1):
        print(f"\n[{numero}/{len(consultas)}] {consulta['id']}")
        pregunta = consulta["pregunta"]
        referencia = consulta["respuesta_referencia"]
        bm25 = buscar_bm25_preparado(pregunta, preparado_bm25, k=candidatos)
        # Esta es la única generación del embedding para esta pregunta.
        vectorial = buscar_vectorial(pregunta, coleccion, k=candidatos, where=where)
        hibrida = combinar_resultados(bm25, vectorial, k=max(valores_k), constante=constante)
        rankings = {"bm25": bm25, "vectorial": vectorial, "hibrida": hibrida}
        for k in valores_k:
            for nombre, resultados in rankings.items():
                contexto = resultados[:k]
                puntajes_retrieval = (
                    metricas(contexto, consulta["evidencia"], k)
                    if not consulta["fuera_de_base"] else {}
                )
                print(f"  {nombre} | k={k}: generación y evaluación con los dos jueces")
                muestra = {
                    "id": consulta["id"], "pregunta": pregunta,
                    "tipo": consulta["tipo"], "buscador": nombre, "k": k,
                    "fuera_de_base": consulta["fuera_de_base"],
                    "ids_recuperados": [chunk["id"] for chunk in contexto],
                    **puntajes_retrieval,
                }
                resultado = generar_y_evaluar(
                    pregunta, contexto, referencia, generador, juez, juez_calidad,
                    muestra=muestra,
                )
                evaluaciones.append({**muestra, **resultado})
    return evaluaciones


def mostrar_tabla(evaluaciones, k, indicadores, resumir):
    """Comparte el formato de las tablas de retrieval y generación."""
    titulos = [titulo.replace("@k", f"@{k}") for _, titulo, _, _ in indicadores]
    anchos = [max(12, len(titulo) + 2) for titulo in titulos]
    encabezado = f"{'Buscador':<12}{'Preguntas':>10}" + "".join(
        titulo.rjust(ancho) for titulo, ancho in zip(titulos, anchos)
    )
    print(encabezado)
    print("-" * len(encabezado))
    for nombre in ("bm25", "vectorial", "hibrida"):
        filas = [fila for fila in evaluaciones if fila["k"] == k and fila["buscador"] == nombre]
        resumen = resumir(filas) if filas else {}
        valores = [
            format(resumen[clave], formato) if resumen.get(clave) is not None else "—"
            for clave, _, formato, _ in indicadores
        ]
        print(f"{nombre:<12}{len(filas):>10}" + "".join(
            valor.rjust(ancho) for valor, ancho in zip(valores, anchos)
        ))


def mostrar_resumen(evaluaciones, valores_k):
    """Separa retrieval, fidelidad, calidad y rechazo de preguntas fuera de base."""
    retrieval = [fila for fila in evaluaciones if not fila["fuera_de_base"]]
    fuera_de_base = [fila for fila in evaluaciones if fila["fuera_de_base"]]
    for k in valores_k:
        print(f"\nk = {k} | Retrieval")
        mostrar_tabla(retrieval, k, INDICADORES, resumir_metricas)
        print(f"\nk = {k} | Generación y fidelidad")
        mostrar_tabla(evaluaciones, k, INDICADORES_GENERACION, resumir_faithfulness)
        print(f"\nk = {k} | Relevancia y correctitud (escala de 1 a 5)")
        mostrar_tabla(evaluaciones, k, INDICADORES_CALIDAD, resumir_relevancia_correctitud)
        print(f"\nk = {k} | Rechazo correcto de preguntas fuera de base")
        mostrar_tabla(fuera_de_base, k, INDICADORES_RECHAZO, resumir_rechazo)

    print("\nReferencias de los indicadores:")
    for grupo, indicadores in (
        ("Retrieval", INDICADORES),
        ("Faithfulness", INDICADORES_GENERACION),
        ("Relevancia/correctitud", INDICADORES_CALIDAD),
        ("Rechazo fuera de base", INDICADORES_RECHAZO),
    ):
        print(f"  {grupo}:")
        for _, titulo, _, descripcion in indicadores:
            print(f"    {titulo}: {descripcion}")
    print("Faithfulness: Evaluables + No evaluables + Errores = Preguntas.")
    print("Modo estricto: los fallos de un juez invalidan la muestra e interrumpen la corrida sin resumen final.")
    print("Relevancia/correctitud: Evaluables + Errores = Preguntas. — indica que no hay puntajes válidos para promediar.")
    print("Rechazo: Evaluables + Errores = Preguntas fuera de base. — indica que no hay casos evaluables.")
    print("El rechazo se calcula sin un juez adicional y no cambia las respuestas ni el contexto recuperado.")
    print("Retrieval excluye las preguntas con fuera_de_base=true, porque no tienen evidencia válida.")
    print("Generación y jueces incluyen todas las preguntas, también las que requieren abstenerse.")
    print("Retrieval compara frases de evidencia, normalizando espacios, mayúsculas y marcas Markdown simples.")
    print("Faithfulness usa un LLM como juez sobre la respuesta y exactamente los chunks usados para generarla.")
    print("Relevancia/correctitud compara la misma respuesta con la pregunta y respuesta_referencia del golden.")
    errores = sorted({
        fila[campo] for fila in evaluaciones
        for campo in ("error_generacion", "error_faithfulness", "error_relevancia_correctitud")
        if fila.get(campo)
    })
    if errores:
        print("\nErrores encontrados:")
        for error in errores:
            print(f"  {error}")


def main():
    parser = argparse.ArgumentParser(description="Evalúa retrieval, generación, faithfulness, relevancia, correctitud y rechazo con los tres buscadores.")
    parser.add_argument("archivo", nargs="?", type=Path, default=Path("evals/dataset.jsonl"), help="Golden JSONL (default: evals/dataset.jsonl).")
    parser.add_argument("--collection", required=True, help="Colección a evaluar.")
    parser.add_argument("--provider", choices=["openai", "gemini", "nvidia"], help="Proveedor de generación; por defecto RAG.PROVIDER o LLM_PROVIDERS.")
    parser.add_argument("--model", help="Modelo de generación; por defecto RAG.MODEL o el MODEL_ID de .env.")
    parser.add_argument("--prompt", type=Path, help="Prompt de generación relativo a la raíz; por defecto RAG.PROMPT_FILE.")
    parser.add_argument("--judge-provider", choices=["openai", "gemini", "nvidia"], help="Proveedor de ambos jueces; por defecto el mismo elegido para generación.")
    parser.add_argument("--k", type=int, nargs="+", default=[3, 5], help="Valores de k a evaluar (default: 3 5).")
    parser.add_argument("--candidatos", type=int, help="Candidatos por buscador, al menos el mayor k; por defecto RAG.CANDIDATOS.")
    parser.add_argument("--rrf-constant", type=int, help="Constante RRF; por defecto RAG.RRF_CONSTANT.")
    parser.add_argument("--db-path", type=Path, help="Carpeta de la base relativa a la raíz; por defecto RAG.DB_PATH.")
    args = parser.parse_args()
    valores_k = sorted(set(args.k))
    if min(valores_k) <= 0:
        parser.error("k debe ser positivo.")
    if args.model is not None and not args.model.strip():
        parser.error("model debe tener contenido.")
    raiz = RAIZ
    try:
        consultas = cargar_golden(raiz / args.archivo)
        load_dotenv(raiz / ".env")
        config = AppConfig(raiz / "config/config.toml")
        directorio = raiz / Path(args.db_path if args.db_path is not None else config.rag.get("DB_PATH", "data/chroma"))
        coleccion = abrir_coleccion(args.collection, directorio)
        candidatos = args.candidatos if args.candidatos is not None else config.rag.get("CANDIDATOS", 20)
        constante = args.rrf_constant if args.rrf_constant is not None else config.rag.get("RRF_CONSTANT", 60)
        router_generacion = crear_router_generacion(config, args.provider, args.model)
        router_juez = Router(config, provider=args.judge_provider or router_generacion.primary)
        router_juez.stage = "faithfulness"
        router_calidad = Router(config, provider=args.judge_provider or router_generacion.primary)
        router_calidad.stage = "relevancia_correctitud"
        generador = GeneradorRespuestas(router_generacion, args.prompt)
        juez = JuezFaithfulness(router_juez)
        juez_calidad = JuezRelevanciaCorrectitud(router_calidad)
        print(f"Evaluando el golden con la colección {coleccion.name}...")
        print(f"Modo estricto | Timeout de chat: {config.llm_timeout_seconds:g} s por solicitud | Máximo de intentos: {config.max_intentos}")
        evaluaciones = evaluar_golden(
            consultas, coleccion, valores_k=valores_k,
            candidatos=candidatos, constante=constante,
            generador=generador, juez=juez, juez_calidad=juez_calidad,
        )
        datos_coleccion = coleccion.metadata or {}
        fuera_de_base = sum(consulta["fuera_de_base"] for consulta in consultas)
        print("\n=== RESUMEN DE EVALUACIÓN DEL GOLDEN ===")
        print(f"Colección: {coleccion.name} | Estrategia: {datos_coleccion.get('estrategia', 'sin indicar')}")
        print(f"Modelo de embeddings: {datos_coleccion.get('modelo', 'sin indicar')}")
        print(f"NPZ de origen: {datos_coleccion.get('indice', 'sin indicar')}")
        print(f"Golden: {args.archivo}")
        print(f"Preguntas: {len(consultas)} totales | {len(consultas) - fuera_de_base} con evidencia | {fuera_de_base} fuera de base")
        print(f"Candidatos por buscador: {candidatos} | Constante RRF: {constante}")
        for etiqueta, componente in (
            ("Generador", generador),
            ("Juez de faithfulness", juez),
            ("Juez de relevancia/correctitud", juez_calidad),
        ):
            proveedor = componente.router.primary
            adaptador = componente.router.adapters[proveedor]
            modelo = adaptador.model or adaptador.model_override or os.getenv(f"{proveedor.upper()}_MODEL_ID", "").strip() or "sin indicar"
            print(f"{etiqueta}: {proveedor} | Modelo: {modelo}")
            print(f"Prompt: {componente.archivo_prompt.name} | Versión: {componente.version}")
        mostrar_resumen(evaluaciones, valores_k)
    except MuestraInvalidaError as error:
        parser.exit(
            1, f"\n=== EVALUACIÓN INTERRUMPIDA ===\n{error}\n"
            "Corrida INCOMPLETA: no se presenta un resumen final.\n",
        )
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar un embedding ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
