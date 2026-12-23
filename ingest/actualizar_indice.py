"""Crea un NPZ completo nuevo, reutilizando vectores del índice anterior.

El JSONL debe incluir todos los chunks de cada documento a actualizar.
Los documentos ausentes del JSONL se conservan. No se conecta a Chroma.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAIError

from ingest.embeddings import generar_embeddings
from ingest.indice import cargar_indice, guardar_indice_npz
from src.archivos_jsonl import cargar_chunks
from src.embeddings import preparar_generador_embeddings, validar_config_embedding
from src.errors import ErrorAplicacion


def validar_chunks(chunks, *, exigir_hash):
    """Valida identidad, metadatos y hash_chunk antes de generar embeddings."""
    por_id = {}
    for chunk in chunks:
        id_ = chunk.get("id")
        texto = chunk.get("text")
        meta = chunk.get("metadatos")
        if not isinstance(id_, str) or not id_.strip() or id_ in por_id:
            raise ValueError("Los IDs deben ser textos no vacíos y no repetirse.")
        if not isinstance(texto, str) or not texto.strip() or not isinstance(meta, dict):
            raise ValueError(f"El chunk {id_} debe tener texto y metadatos.")
        if not isinstance(meta.get("doc"), str) or not meta["doc"].strip():
            raise ValueError(f"El chunk {id_} debe indicar doc en sus metadatos.")
        for clave, valor in meta.items():
            if not isinstance(clave, str) or not clave or type(valor) not in (str, int, float, bool):
                raise ValueError(f"Los metadatos de {id_} deben ser campos planos sin nulls.")
            if type(valor) is float and not math.isfinite(valor):
                raise ValueError(f"Los metadatos de {id_} deben contener números finitos.")
        hash_texto = hashlib.sha256(texto.encode("utf-8")).hexdigest()[:12]
        # Los NPZ antiguos pueden no tener hash_chunk; su texto permite calcularlo.
        hash_guardado = meta.get("hash_chunk") if exigir_hash else meta.get("hash_chunk", hash_texto)
        if hash_guardado != hash_texto:
            raise ValueError(f"El hash_chunk de {id_} no coincide con su texto.")
        por_id[id_] = chunk
    return por_id


def actualizar_indice(archivo_anterior, archivo_chunks, destino, tamano_lote=16):
    """Guarda otra versión completa; reemplaza solo los documentos del JSONL.

    Dentro de esos documentos, los IDs que ya no aparecen se retiran del nuevo
    NPZ. El archivo anterior conserva todos sus chunks y vectores originales.
    """
    anterior = Path(archivo_anterior).resolve()
    entrada = Path(archivo_chunks).resolve()
    destino = Path(destino).resolve()
    if destino.suffix.lower() != ".npz" or destino in (anterior, entrada):
        raise ValueError("El destino debe ser otro archivo con extensión .npz.")
    if destino.exists():
        raise ValueError("El destino ya existe. Elegí otro nombre para conservarlo.")
    if type(tamano_lote) is not int or not 1 <= tamano_lote <= 32:
        raise ValueError("El tamaño del lote debe estar entre 1 y 32.")

    indice = cargar_indice(anterior)
    modelo = str(indice["modelo"].item())
    if "embedding_config" not in indice or indice["embedding_config"].size != 1:
        raise ValueError("El NPZ anterior debe indicar embedding_config.")
    configuracion = json.loads(str(indice["embedding_config"].item()))
    validar_config_embedding(modelo, configuracion)
    matriz = indice["vectores"]
    if not np.isfinite(matriz).all() or not np.any(matriz != 0, axis=1).all():
        raise ValueError("El NPZ anterior contiene vectores no finitos o nulos.")

    anteriores = validar_chunks([
        {
            "id": str(id_), "text": str(texto), "metadatos": json.loads(str(meta)),
            "embedding": vector.tolist(), "embedding_model": modelo,
            "embedding_config": configuracion,
        }
        for id_, texto, meta, vector in zip(
            indice["ids"], indice["textos"], indice["metadatos"], matriz,
        )
    ], exigir_hash=False)
    nuevos = validar_chunks(cargar_chunks(entrada), exigir_hash=True)
    estrategias = {chunk["metadatos"].get("estrategia") for chunk in anteriores.values()}
    if len(estrategias) != 1 or not estrategias <= {"seccion", "fijo"}:
        raise ValueError("El NPZ anterior debe usar una única estrategia: seccion o fijo.")
    if any(chunk["metadatos"].get("estrategia") not in estrategias for chunk in nuevos.values()):
        raise ValueError("El JSONL y el NPZ deben usar la misma estrategia de chunking.")

    documentos = {chunk["metadatos"]["doc"] for chunk in nuevos.values()}
    # Conservamos otros documentos y retiramos los IDs ausentes de los actualizados.
    resultado = {
        id_: chunk for id_, chunk in anteriores.items()
        if chunk["metadatos"]["doc"] not in documentos or id_ in nuevos
    }
    eliminados = len(anteriores) - len(resultado)
    pendientes = []
    nuevos_ids = modificados = solo_metadatos = sin_cambios = 0
    for id_, chunk in nuevos.items():
        previo = anteriores.get(id_)
        if previo and previo["metadatos"]["doc"] != chunk["metadatos"]["doc"]:
            raise ValueError(f"El ID {id_} ya pertenece a otro documento.")
        if previo is None:
            nuevos_ids += 1
            pendientes.append(chunk)
        elif previo["text"] != chunk["text"]:
            # Ambos hashes ya se validaron contra sus respectivos textos.
            modificados += 1
            pendientes.append(chunk)
        else:
            solo_metadatos += previo["metadatos"] != chunk["metadatos"]
            sin_cambios += previo["metadatos"] == chunk["metadatos"]
            resultado[id_] = {
                **chunk, "embedding": previo["embedding"],
                "embedding_model": modelo, "embedding_config": configuracion,
            }

    print(f"Modelo del NPZ anterior: {modelo} | Proveedor: {configuracion['provider']}")
    print(f"Chunks nuevos: {nuevos_ids} | Texto modificado: {modificados}")
    print(f"Solo metadatos: {solo_metadatos} | Sin cambios en el documento: {sin_cambios}")
    print(f"Chunks retirados del nuevo NPZ: {eliminados}")
    print(f"Embeddings a generar: {len(pendientes)}")
    if pendientes:
        generar_vectores = preparar_generador_embeddings(
            modelo, configuracion, [chunk["text"] for chunk in pendientes],
        )
        generados = generar_embeddings(pendientes, generar_vectores, modelo, tamano_lote)
        for chunk in generados:
            vector = chunk["embedding"]
            if len(vector) != matriz.shape[1] or not any(valor != 0 for valor in vector):
                raise ValueError("Los vectores nuevos deben coincidir en dimensión con el NPZ anterior y no ser nulos.")
            resultado[chunk["id"]] = {**chunk, "embedding_config": configuracion}

    # La creación exclusiva también protege el destino si apareció durante la generación.
    guardar_indice_npz(list(resultado.values()), destino, sobrescribir=False)
    print(f"Vectores reutilizados: {len(resultado) - len(pendientes)}")
    print(f"El NPZ anterior se conserva: {anterior}")


def main():
    parser = argparse.ArgumentParser(description="Crea un NPZ completo nuevo reutilizando los vectores anteriores.")
    parser.add_argument("indice", type=Path, help="NPZ anterior con modelo y embedding_config.")
    parser.add_argument("chunks", type=Path, help="JSONL con todos los chunks de cada documento a actualizar.")
    parser.add_argument("--output", type=Path, required=True, help="NPZ nuevo; no debe existir.")
    parser.add_argument("--batch-size", type=int, default=16, help="Chunks por lote, entre 1 y 32 (default: 16).")
    args = parser.parse_args()
    raiz = Path(__file__).resolve().parents[1]
    try:
        load_dotenv(raiz / ".env")
        actualizar_indice(raiz / args.indice, raiz / args.chunks, raiz / args.output, args.batch_size)
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar los embeddings ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
