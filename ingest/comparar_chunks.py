"""Compara una nueva versión de un documento con Chroma, sin guardar cambios.

Ejemplo desde la raíz:
python -m ingest.comparar_chunks data/corpus/finance_processes.md --doc finance_processes --collection nubbix_openai_sections --version 1
"""

import argparse
from pathlib import Path

from chromadb.errors import ChromaError

from src.compartido.rutas import RAIZ
from ingest.chunking import crear_chunks
from ingest.ingest import cargar_metadatos_corpus
from src.compartido.datos.chroma_db import abrir_coleccion
from src.compartido.datos.chunks import calcular_hash, validar_chunks


def comparar_chunks(chunks, coleccion):
    """Clasifica chunks completos por documento; solo lee textos y metadatos.

    Cada documento incluido debe estar completo para detectar sus chunks
    eliminados. Los documentos ausentes del lote quedan fuera de la comparación.
    """
    if not chunks:
        raise ValueError("No hay chunks para comparar.")
    nuevos = validar_chunks(chunks)
    documentos = {chunk["metadatos"]["doc"] for chunk in nuevos.values()}
    estrategia = (coleccion.metadata or {}).get("estrategia")
    if estrategia not in ("seccion", "fijo"):
        raise ValueError("La colección debe indicar una estrategia: seccion o fijo.")
    if any(chunk["metadatos"].get("estrategia") != estrategia for chunk in nuevos.values()):
        raise ValueError("Los chunks y la colección deben usar la misma estrategia.")

    chunks_existentes = []
    cantidad = coleccion.count()
    if cantidad:
        for doc in sorted(documentos):
            datos = coleccion.get(limit=cantidad, where={"doc": doc}, include=["documents", "metadatas"])
            chunks_existentes.extend(
                {"id": id_, "text": texto, "metadatos": meta}
                for id_, texto, meta in zip(datos["ids"], datos["documents"], datos["metadatas"])
            )
    existentes = validar_chunks(chunks_existentes, exigir_hash=False)

    grupos = {nombre: [] for nombre in ("nuevos", "modificados", "solo_metadatos", "sin_cambios", "eliminados")}
    for id_, chunk in nuevos.items():
        anterior = existentes.get(id_)
        hash_anterior = calcular_hash(anterior["text"]) if anterior else None
        meta = chunk["metadatos"]
        meta_anterior = anterior["metadatos"] if anterior else {}
        campos = sorted(campo for campo in set(meta) | set(meta_anterior) if meta.get(campo) != meta_anterior.get(campo))
        if anterior is None:
            grupo = "nuevos"
        elif hash_anterior != meta["hash_chunk"]:
            grupo = "modificados"
        elif campos:
            grupo = "solo_metadatos"
        else:
            grupo = "sin_cambios"
        grupos[grupo].append({
            "id": id_, "hash_chunk_anterior": hash_anterior,
            "hash_chunk_nuevo": meta["hash_chunk"], "campos_metadatos": campos,
        })
    for id_ in sorted(set(existentes) - set(nuevos)):
        grupos["eliminados"].append({
            "id": id_, "hash_chunk_anterior": calcular_hash(existentes[id_]["text"]),
            "hash_chunk_nuevo": None, "campos_metadatos": [],
        })
    return grupos


def main():
    parser = argparse.ArgumentParser(description="Compara un Markdown completo con los chunks existentes en Chroma.")
    parser.add_argument("archivo", type=Path, help="Documento Markdown nuevo o modificado.")
    parser.add_argument("--collection", required=True, help="Colección existente con la que comparar.")
    parser.add_argument("--doc", help="Identidad del documento, sin .md. Permite comparar un archivo renombrado con el original.")
    parser.add_argument("--strategy", choices=["sections", "fixed"], default="sections", help="Estrategia de la colección (default: sections).")
    parser.add_argument("--chunk-size", type=int, default=120, help="Tokens por ventana fija (default: 120).")
    parser.add_argument("--overlap", type=int, default=30, help="Solapamiento para tamaño fijo (default: 30).")
    parser.add_argument("--version", type=int, help="Versión a comparar; por defecto la definida en corpus_metadata.json.")
    parser.add_argument("--db-path", type=Path, default=Path("data/chroma"), help="Carpeta de la base (default: data/chroma).")
    args = parser.parse_args()
    if args.archivo.suffix.lower() != ".md":
        parser.error("El archivo de entrada debe ser Markdown (.md).")
    if args.doc is not None and (not args.doc.strip() or Path(args.doc).name != args.doc or args.doc.endswith(".md")):
        parser.error("doc debe ser el nombre lógico del documento, sin ruta ni extensión .md.")
    if args.version is not None and args.version < 1:
        parser.error("version debe ser un entero positivo.")
    if args.strategy == "fixed" and (args.chunk_size <= 0 or not 0 <= args.overlap < args.chunk_size):
        parser.error("Se requiere chunk-size > 0 y 0 <= overlap < chunk-size.")
    raiz = RAIZ
    archivo = raiz / args.archivo
    doc = args.doc or archivo.stem
    source = f"{doc}.md"

    try:
        metadatos = cargar_metadatos_corpus(raiz / "data/corpus_metadata.json")
        if source not in metadatos:
            raise ValueError(
                f"Faltan metadatos para {source} en data/corpus_metadata.json. "
                "Si es una nueva versión de otro archivo, indicá --doc con el nombre original sin .md."
            )
        texto = archivo.read_text(encoding="utf-8-sig")
        if not texto.strip():
            raise ValueError("El documento está vacío.")
        datos_doc = metadatos[source]
        chunks = crear_chunks(
            texto, source, args.strategy, args.chunk_size, args.overlap,
            version=args.version if args.version is not None else datos_doc["version"],
            vigente_desde=datos_doc["vigente_desde"],
        )
        coleccion = abrir_coleccion(args.collection, raiz / args.db_path)
        grupos = comparar_chunks(chunks, coleccion)
        lineas = [
            "\n=== Comparación de chunks ===",
            f"Archivo: {archivo.name}",
            f"Documento: {doc}",
            f"Colección: {coleccion.name}",
            "Modo: solo lectura, sin embeddings ni cambios en Chroma.",
            "hash_chunk identifica el texto de cada fragmento.",
            "hash_doc identifica el documento completo.",
        ]
        for nombre, registros in grupos.items():
            lineas.append(f"\n{nombre.replace('_', ' ').capitalize()}: {len(registros)}")
            for registro in registros:
                lineas.append(f"  {registro['id']}")
                anterior = registro["hash_chunk_anterior"]
                nuevo = registro["hash_chunk_nuevo"]
                if anterior == nuevo:
                    lineas.append(f"    hash_chunk sin cambios: {nuevo}")
                else:
                    lineas.append(f"    hash_chunk anterior (Chroma): {anterior or '—'}")
                    lineas.append(f"    hash_chunk nuevo (archivo):   {nuevo or '—'}")
                if nombre in ("modificados", "solo_metadatos") and registro["campos_metadatos"]:
                    lineas.append(f"    Metadatos diferentes: {', '.join(registro['campos_metadatos'])}")
        lineas.extend([
            "\nLos cambios de metadatos permiten conservar el vector existente.",
            "Esta comparación no borra registros ausentes del documento nuevo.",
            "=== Fin del reporte ===",
        ])
        print("\n".join(lineas))
    except (ChromaError, OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
