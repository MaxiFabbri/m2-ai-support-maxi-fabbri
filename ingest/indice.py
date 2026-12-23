"""Lee índices NumPy y guarda embeddings de un JSONL como NPZ, sin llamar a APIs.

Ejemplo desde la raíz:
python -m ingest.indice data/embeddings/nubbix_sections.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.archivos_jsonl import cargar_chunks


def cargar_indice(archivo):
    """Lee un NPZ sin pickle y conserva el orden de sus arrays."""
    campos = ("vectores", "ids", "textos", "metadatos", "modelo")
    with np.load(archivo, allow_pickle=False) as archivo_npz:
        faltantes = set(campos) - set(archivo_npz.files)
        if faltantes:
            raise ValueError(f"Faltan campos en el índice: {', '.join(sorted(faltantes))}.")
        indice = {campo: archivo_npz[campo] for campo in campos}
        # Los índices anteriores no incluían la configuración del proveedor.
        if "embedding_config" in archivo_npz.files:
            indice["embedding_config"] = archivo_npz["embedding_config"]

    vectores = indice["vectores"]
    if vectores.ndim != 2 or vectores.shape[0] == 0 or vectores.shape[1] == 0:
        raise ValueError("El índice debe contener una matriz de vectores no vacía.")
    for campo in ("ids", "textos", "metadatos"):
        datos = indice[campo]
        if datos.ndim != 1 or len(datos) != len(vectores):
            raise ValueError(f"El campo {campo} debe tener una entrada por cada vector.")
    if indice["modelo"].size != 1:
        raise ValueError("El índice debe indicar un único modelo de embeddings.")
    return indice


def guardar_indice_npz(chunks, archivo, *, sobrescribir=True):
    """Cada posición conecta un vector con su ID, texto y metadatos.

    sobrescribir=False conserva cualquier archivo que ya exista en el destino.
    """
    if not chunks:
        raise ValueError("No hay chunks para guardar en el índice.")

    # Una fila por chunk y una columna por dimensión del embedding.
    # Usamos los vectores existentes; no volvemos a generarlos.
    vectores = np.array([chunk["embedding"] for chunk in chunks], dtype=np.float32)
    if vectores.ndim != 2 or vectores.shape[1] == 0:
        raise ValueError("Los embeddings deben formar una matriz de vectores de igual longitud.")
    if not np.isfinite(vectores).all():
        raise ValueError("Los embeddings deben contener solamente números finitos.")
    # Para explorar: print(vectores.shape), print(vectores[0, :5])

    # Las cuatro listas mantienen exactamente el mismo orden.
    ids = np.array([chunk["id"] for chunk in chunks], dtype=str)
    textos = np.array([chunk["text"] for chunk in chunks], dtype=str)
    metadatos = np.array([
        json.dumps(chunk["metadatos"], ensure_ascii=False, allow_nan=False)
        for chunk in chunks
    ], dtype=str)
    # Para explorar: print(ids[0]), print(textos[0]), print(json.loads(metadatos[0]))

    if len(set(ids.tolist())) != len(ids):
        raise ValueError("El archivo contiene IDs de chunks repetidos.")
    modelo = chunks[0]["embedding_model"]
    if not isinstance(modelo, str) or not modelo.strip():
        raise ValueError("Falta el nombre del modelo de embeddings.")
    if any(chunk["embedding_model"] != modelo for chunk in chunks):
        raise ValueError("Todos los embeddings del índice deben usar el mismo modelo.")
    configuracion = chunks[0].get("embedding_config", {})
    if not isinstance(configuracion, dict) or any(
        chunk.get("embedding_config", {}) != configuracion for chunk in chunks
    ):
        raise ValueError("Todos los embeddings deben usar la misma configuración.")
    config_json = json.dumps(configuracion, ensure_ascii=False, allow_nan=False)

    destino = Path(archivo)
    if destino.suffix.lower() != ".npz":
        raise ValueError("El archivo de salida debe tener extensión .npz.")
    destino.parent.mkdir(parents=True, exist_ok=True)

    # Un solo archivo contiene todos estos arrays, identificados por su nombre.
    with destino.open("wb" if sobrescribir else "xb") as salida:
        np.savez(
            salida,
            vectores=vectores,
            ids=ids,
            textos=textos,
            metadatos=metadatos,
            modelo=np.array(modelo),
            # Conserva proveedor, ventana local y normalización para comparar.
            # Los JSONL anteriores, sin este campo, se guardan con {}.
            embedding_config=np.array(config_json),
        )
    print(f"{destino} · {vectores.shape[0]} vectores de {vectores.shape[1]} dimensiones · modelo {modelo}")


def main():
    parser = argparse.ArgumentParser(description="Guarda un JSONL de embeddings como índice .npz.")
    parser.add_argument("archivo", type=Path, help="JSONL con los embeddings ya generados.")
    parser.add_argument("--output", type=Path, help="Destino; por defecto data/indices/<nombre>.npz.")
    args = parser.parse_args()
    raiz = Path(__file__).resolve().parents[1]
    entrada = raiz / args.archivo
    destino = raiz / args.output if args.output else raiz / "data/indices" / f"{entrada.stem}.npz"
    if entrada.resolve() == destino.resolve():
        parser.error("El destino debe ser distinto del JSONL original.")

    try:
        chunks = cargar_chunks(entrada)
        guardar_indice_npz(chunks, destino)
    except KeyError as error:
        parser.exit(1, f"Error: falta el campo {error} en un chunk. Usá el JSONL de data/embeddings/, que ya contiene los vectores.\n")
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
