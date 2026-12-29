"""Carga un índice NPZ en Chroma usando los embeddings que ya contiene.

Ejemplo desde la raíz del proyecto:
python -m ingest.cargar_chroma data/indices/nubbix_sections.npz --collection nubbix_openai_sections

Para sincronizar una colección existente con un NPZ completo, agregá --sync.
"""

import argparse
import json
import math
from pathlib import Path

import chromadb
import numpy as np
from chromadb.errors import ChromaError

from src.compartido.rutas import RAIZ
from src.compartido.datos.indice import cargar_indice
from src.compartido.datos.chroma_db import abrir_coleccion
from src.compartido.datos.embeddings import validar_config_embedding


def cargar_en_chroma(archivo, directorio, nombre_coleccion, *, sincronizar=False):
    """Valida y carga los vectores guardados, sin cargar modelos ni claves.

    sincronizar=True deja una colección existente con los registros del NPZ
    completo, incluidos textos y metadatos. Los IDs ausentes se eliminan.
    La escritura por lotes no es atómica; se puede repetir desde el mismo NPZ.
    """
    indice = cargar_indice(archivo)
    ids = indice["ids"].tolist()
    textos = indice["textos"].tolist()
    vectores = indice["vectores"]
    metadatos = [json.loads(valor) for valor in indice["metadatos"].tolist()]
    modelo = indice["modelo"].item()
    config_embedding = json.loads(indice["embedding_config"].item()) if "embedding_config" in indice else {}

    # Validamos antes de guardar registros para no escribir un índice incompleto.
    if not isinstance(config_embedding, dict):
        raise ValueError("embedding_config debe ser un objeto JSON.")
    config_guardada = None
    if not config_embedding:
        if sincronizar:
            raise ValueError("Para sincronizar, el NPZ debe incluir embedding_config completo.")
        # Un NPZ antiguo solo puede reutilizar una configuración ya registrada
        # explícitamente en la colección, con el mismo modelo.
        try:
            existente = abrir_coleccion(nombre_coleccion, directorio)
        except (ChromaError, ValueError) as error:
            raise ValueError(
                "El NPZ no incluye embedding_config. Solo se puede recargar "
                "en una colección existente que ya tenga la configuración original completa."
            ) from error
        datos_existentes = existente.metadata or {}
        if datos_existentes.get("modelo") != modelo:
            raise ValueError("El modelo del NPZ no coincide con el de la colección existente.")
        config_guardada = datos_existentes.get("embedding_config", "{}")
        config_embedding = json.loads(config_guardada)
    validar_config_embedding(modelo, config_embedding)
    if any(not isinstance(id_, str) or not id_.strip() for id_ in ids) or len(set(ids)) != len(ids):
        raise ValueError("Los IDs deben ser textos no vacíos y no estar repetidos.")
    if any(not isinstance(texto, str) or not texto.strip() for texto in textos):
        raise ValueError("Cada vector debe tener un texto con contenido.")
    if not np.isfinite(vectores).all() or np.any(np.linalg.norm(vectores, axis=1) == 0):
        raise ValueError("Los vectores deben contener números finitos y tener norma distinta de cero.")
    for meta in metadatos:
        if not isinstance(meta, dict) or not meta:
            raise ValueError("Cada chunk debe tener un objeto de metadatos no vacío.")
        # Nuestro corpus usa campos planos. Si hay un null, avisamos sin omitirlo.
        for clave, valor in meta.items():
            if not isinstance(clave, str) or not clave or type(valor) not in (str, int, float, bool):
                raise ValueError("Los metadatos deben contener campos planos de texto, número o booleano; no se admiten nulls.")
            if clave == "chroma:document":
                raise ValueError("chroma:document es un campo reservado de Chroma.")
            if type(valor) is float and not math.isfinite(valor):
                raise ValueError("Los números de los metadatos deben ser finitos.")
    estrategias = {meta.get("estrategia") for meta in metadatos}
    if len(estrategias) != 1:
        raise ValueError("Todos los chunks deben indicar la misma estrategia.")
    estrategia = next(iter(estrategias))
    if not isinstance(estrategia, str) or not estrategia.strip():
        raise ValueError("Los metadatos deben indicar una estrategia no vacía.")

    # La colección registra cómo se generaron los vectores para futuras consultas.
    datos_coleccion = {
        "modelo": modelo,
        "dimension": int(vectores.shape[1]),
        "estrategia": estrategia,
        "embedding_config": config_guardada if config_guardada is not None else json.dumps(config_embedding, ensure_ascii=False, sort_keys=True, allow_nan=False),
        "indice": Path(archivo).name,
    }
    # Sincronizar requiere una colección existente. Abrirla no genera embeddings.
    coleccion = abrir_coleccion(nombre_coleccion, directorio) if sincronizar else None
    cliente = chromadb.PersistentClient(path=str(directorio))
    if sincronizar:
        datos_actuales = coleccion.metadata or {}
        for campo in ("modelo", "dimension", "estrategia"):
            if datos_actuales.get(campo) != datos_coleccion[campo]:
                raise ValueError(f"El campo {campo} del NPZ no coincide con el de la colección.")
        config_actual = json.loads(datos_actuales.get("embedding_config", "{}"))
        validar_config_embedding(modelo, config_actual)
        if config_actual != config_embedding:
            raise ValueError("embedding_config del NPZ no coincide con el de la colección.")
        if (coleccion.configuration.get("hnsw") or {}).get("space") != "cosine":
            raise ValueError("La colección debe usar HNSW con distancia cosine.")

        cantidad = coleccion.count()
        guardados = coleccion.get(limit=cantidad, include=["metadatas"]) if cantidad else {"ids": [], "metadatas": []}
        metadatos_anteriores = dict(zip(guardados["ids"], guardados["metadatas"]))
        ids_eliminados = sorted(set(guardados["ids"]) - set(ids))
        print(f"Sincronizando desde: {Path(archivo).name}")
        print(f"Registros a cargar: {len(ids)} | IDs a eliminar: {len(ids_eliminados)}")
        # Chroma combina los metadatos. Enviar None retira los campos anteriores
        # ausentes del NPZ, para que cada registro refleje exactamente el archivo.
        for id_, meta in zip(ids, metadatos):
            for clave in metadatos_anteriores.get(id_) or {}:
                if clave not in meta:
                    meta[clave] = None
    else:
        coleccion = cliente.get_or_create_collection(
            name=nombre_coleccion,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,  # Chroma no genera embeddings.
            metadata=datos_coleccion,
        )
        # La carga inicial conserva la protección contra mezclar índices.
        if coleccion.metadata != datos_coleccion:
            raise ValueError("La colección existente pertenece a otro índice o configuración. Usá --sync para sincronizar un NPZ completo compatible, o elegí otro nombre con --collection.")

    # Siempre pasamos embeddings explícitos: se usan los vectores del NPZ.
    tamano_lote = cliente.get_max_batch_size()
    for inicio in range(0, len(ids), tamano_lote):
        fin = inicio + tamano_lote
        coleccion.upsert(
            ids=ids[inicio:fin],
            embeddings=vectores[inicio:fin],
            documents=textos[inicio:fin],
            metadatas=metadatos[inicio:fin],
        )
    if sincronizar:
        # Primero cargamos el NPZ; después quitamos los IDs que ya no contiene.
        for inicio in range(0, len(ids_eliminados), tamano_lote):
            coleccion.delete(ids=ids_eliminados[inicio:inicio + tamano_lote])
        # Registramos el archivo cargado solo cuando terminaron todos los lotes.
        coleccion.modify(metadata={**datos_actuales, **datos_coleccion})
    return coleccion


def main():
    parser = argparse.ArgumentParser(description="Carga un NPZ en Chroma sin volver a generar embeddings.")
    parser.add_argument("archivo", type=Path, help="Índice .npz con vectores, IDs, textos y metadatos.")
    parser.add_argument("--collection", required=True, help="Nombre de la colección; usá uno distinto para cada índice.")
    parser.add_argument("--sync", action="store_true", help="Sincroniza una colección existente con el NPZ completo y elimina los IDs ausentes del archivo.")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    raiz = RAIZ
    archivo = raiz / args.archivo
    directorio = raiz / args.db_path
    if archivo.suffix.lower() != ".npz":
        parser.error("El archivo de entrada debe tener extensión .npz.")

    try:
        coleccion = cargar_en_chroma(archivo, directorio, args.collection, sincronizar=args.sync)
        print(f"Base guardada en: {directorio}")
        print(f"Colección: {coleccion.name} | Registros totales: {coleccion.count()}")
        print(f"Modelo: {coleccion.metadata['modelo']} | Dimensiones: {coleccion.metadata['dimension']}")
        print(f"Índice registrado: {coleccion.metadata['indice']}")
        print("Se usaron los vectores del NPZ. No se generaron embeddings.")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, EOFError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
