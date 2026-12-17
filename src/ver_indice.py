"""Muestra el contenido de un índice .npz sin modificarlo ni llamar a APIs.

Ejemplo desde la raíz:
python -m src.ver_indice data/indices/nubbix_sections.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np


def cargar_indice(archivo):
    """Carga los arrays del índice y su configuración opcional."""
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


def mostrar_chunk(indice, posicion, valores=10, vector_completo=False):
    """La misma posición identifica el vector, ID, texto y metadatos del chunk."""
    vector = indice["vectores"][posicion]
    metadatos = json.loads(str(indice["metadatos"][posicion]))

    print(f"\n{'=' * 60}")
    print(f"Chunk en posición {posicion} | ID: {indice['ids'][posicion]}")
    if vector_completo:
        print(f"\nVector completo ({len(vector)} dimensiones):")
        print(vector.tolist())
    else:
        cantidad = min(valores, len(vector))
        print(f"\nVector: primeros {cantidad} valores de {len(vector)}:")
        print(vector[:cantidad].tolist())

    print("\nTexto:")
    print(indice["textos"][posicion])
    print("\nMetadatos:")
    print(json.dumps(metadatos, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Abre un índice NPZ y muestra sus chunks por consola.")
    parser.add_argument("archivo", type=Path, help="Archivo .npz creado con ingest.indice.")
    seleccion = parser.add_mutually_exclusive_group()
    seleccion.add_argument("--chunk", type=int, default=0, help="Posición del chunk; comienza en 0 (default: 0).")
    seleccion.add_argument("--todos", action="store_true", help="Mostrar todos los chunks.")
    parser.add_argument("--valores", type=int, default=10, help="Primeros valores del vector a mostrar (default: 10).")
    parser.add_argument("--vector-completo", action="store_true", help="Mostrar todas las dimensiones del vector.")
    args = parser.parse_args()
    if args.valores <= 0:
        parser.error("valores debe ser mayor que cero.")

    raiz = Path(__file__).resolve().parents[1]
    archivo = raiz / args.archivo
    if archivo.suffix.lower() != ".npz":
        parser.error("El archivo de entrada debe tener extensión .npz.")

    try:
        indice = cargar_indice(archivo)
        cantidad, dimensiones = indice["vectores"].shape
        if not args.todos and not 0 <= args.chunk < cantidad:
            raise ValueError(f"La posición del chunk debe estar entre 0 y {cantidad - 1}.")

        print(f"Archivo: {archivo}")
        print(f"Arrays: {', '.join(indice)}")
        print(f"Vectores: {cantidad} | Dimensiones: {dimensiones} | Modelo: {indice['modelo'].item()}")
        if "embedding_config" in indice:
            configuracion = json.loads(indice["embedding_config"].item())
            print(f"Configuración: {json.dumps(configuracion, ensure_ascii=False)}")
        posiciones = range(cantidad) if args.todos else [args.chunk]
        for posicion in posiciones:
            mostrar_chunk(indice, posicion, args.valores, args.vector_completo)
    except (OSError, ValueError, EOFError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
