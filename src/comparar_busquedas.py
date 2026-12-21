"""Compara NumPy exacto y Chroma con los mismos vectores y la misma pregunta.

Ejemplo desde la raíz:
python -m src.comparar_busquedas "¿Cuántos días de vacaciones tengo?" --collection nubbix_openai_sections --k 5
"""

import argparse
from pathlib import Path

import numpy as np

from src.buscar_chroma import generar_vector_pregunta
from src.errors import ErrorAplicacion


def buscar_exacto(ids, vectores, vector, k=5):
    """Calcula la distancia coseno contra todos los vectores y ordena."""
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un número entero mayor que cero.")
    matriz = np.asarray(vectores, dtype=np.float64)
    pregunta = np.asarray(vector, dtype=np.float64)
    if matriz.ndim != 2 or matriz.shape[0] != len(ids) or not ids:
        raise ValueError("Debe haber un ID por vector y al menos un registro.")
    if pregunta.ndim != 1 or pregunta.size == 0 or matriz.shape[1] != pregunta.size:
        raise ValueError("La pregunta y los chunks deben tener la misma cantidad de dimensiones.")
    if not np.isfinite(matriz).all() or not np.isfinite(pregunta).all():
        raise ValueError("Los vectores deben contener solamente números finitos.")
    normas = np.linalg.norm(matriz, axis=1)
    norma_pregunta = np.linalg.norm(pregunta)
    if np.any(normas == 0) or norma_pregunta == 0:
        raise ValueError("Los vectores deben tener norma distinta de cero.")

    # matriz @ pregunta calcula un producto escalar por cada chunk.
    # Dividimos por las normas para obtener la similitud coseno.
    similitudes = (matriz @ pregunta) / (normas * norma_pregunta)
    distancias = 1 - np.clip(similitudes, -1, 1)
    # Menor distancia significa mayor parecido. No se omite ningún candidato.
    posiciones = np.argsort(distancias, kind="stable")[:k]
    return [{"id": ids[i], "distancia": float(distancias[i])} for i in posiciones]


def comparar_busquedas(pregunta, coleccion, k=5):
    """Genera un solo embedding de la pregunta y lo usa en ambos buscadores."""
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise ValueError("La pregunta no puede estar vacía.")
    if type(k) is not int or k <= 0:
        raise ValueError("k debe ser un número entero mayor que cero.")
    if (coleccion.configuration.get("hnsw") or {}).get("space") != "cosine":
        raise ValueError("La comparación requiere una colección con distancia coseno.")
    cantidad = coleccion.count()
    if cantidad == 0:
        raise ValueError("La colección está vacía. Cargá primero un índice NPZ.")

    # Leemos los vectores existentes: no regeneramos los embeddings del corpus.
    datos = coleccion.get(limit=cantidad, include=["embeddings"])
    matriz = np.asarray(datos["embeddings"], dtype=np.float64)
    metadatos = coleccion.metadata or {}
    dimension = metadatos.get("dimension")
    if type(dimension) is not int or matriz.ndim != 2 or matriz.shape[1] != dimension:
        raise ValueError("Las dimensiones guardadas en la colección no coinciden con sus vectores.")

    # Esta función también valida el modelo y embedding_config de la colección.
    vector = generar_vector_pregunta(pregunta, metadatos)
    exacto = buscar_exacto(datos["ids"], matriz, vector, k)
    respuesta = coleccion.query(
        query_embeddings=[vector],
        n_results=min(k, cantidad),
        include=["distances"],
    )
    chroma = [
        {"id": id_, "distancia": distancia}
        for id_, distancia in zip(respuesta["ids"][0], respuesta["distances"][0])
    ]
    return exacto, chroma


def main():
    parser = argparse.ArgumentParser(description="Compara la búsqueda exacta de NumPy con Chroma.")
    parser.add_argument("pregunta", help="Pregunta entre comillas.")
    parser.add_argument("--collection", required=True, help="Nombre de la colección que contiene los vectores.")
    parser.add_argument("--k", type=int, default=5, help="Cantidad máxima de resultados a comparar (default: 5).")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if not args.pregunta.strip() or args.k <= 0:
        parser.error("La pregunta debe tener contenido y k debe ser mayor que cero.")
    raiz = Path(__file__).resolve().parents[1]
    directorio = raiz / args.db_path

    try:
        import chromadb
        from chromadb.errors import ChromaError
        from dotenv import load_dotenv
        from openai import OpenAIError
    except ImportError:
        parser.exit(1, "Falta una dependencia. Ejecutá: python -m pip install -r requirements.txt\n")

    try:
        if not (directorio / "chroma.sqlite3").is_file():
            raise ValueError(f"No hay una base Chroma en {directorio}. Cargá primero un índice con ingest.cargar_chroma.")
        load_dotenv(raiz / ".env")
        cliente = chromadb.PersistentClient(path=str(directorio))
        coleccion = cliente.get_collection(args.collection, embedding_function=None)
        print(f"Colección: {coleccion.name} | Pregunta: {args.pregunta}")
        exacto, chroma = comparar_busquedas(args.pregunta, coleccion, args.k)

        # El ancho se adapta a los IDs, para que no se mezclen las columnas.
        ancho = max(22, max(len(chunk["id"]) for chunk in exacto + chroma))
        print(f"\n{'Pos.':<5} {'NumPy (exacto)':<{ancho}} {'Distancia':>10} | {'Chroma':<{ancho}} {'Distancia':>10}")
        for posicion, (a, b) in enumerate(zip(exacto, chroma), start=1):
            print(f"{posicion:<5} {a['id']:<{ancho}} {a['distancia']:>10.6f} | {b['id']:<{ancho}} {b['distancia']:>10.6f}")
        ids_exacto = [chunk["id"] for chunk in exacto]
        ids_chroma = [chunk["id"] for chunk in chroma]
        print(f"\n¿Mismos IDs y mismo orden? {'Sí' if ids_exacto == ids_chroma else 'No'}")
        print(f"¿Mismos IDs, sin importar el orden? {'Sí' if set(ids_exacto) == set(ids_chroma) else 'No'}")
        print("Menor distancia significa mayor cercanía. Empates y redondeo pueden cambiar el orden.")
        print("Chroma usa una búsqueda aproximada: puede no recuperar todos los vecinos del ranking exacto.")
    except ImportError:
        parser.exit(1, "Para el modelo local, instalá sus dependencias: python -m pip install -r requirements-local.txt\n")
    except OpenAIError as error:
        parser.exit(1, f"OpenAI no pudo generar el embedding ({type(error).__name__}). Revisá clave, acceso al modelo y conexión.\n")
    except (ChromaError, OSError, ValueError, TypeError, RuntimeError, ErrorAplicacion) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
