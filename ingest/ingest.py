"""Ejecutar desde la raíz: python -m ingest.ingest --strategy fixed."""

import argparse
import json
from datetime import date
from pathlib import Path

from ingest.chunking import crear_chunks


RAIZ = Path(__file__).resolve().parents[1]


def cargar_corpus(carpeta):
    """Lee los Markdown en orden estable y sin modificar los originales."""
    archivos = sorted(carpeta.glob("*.md"))
    if not archivos:
        raise ValueError(f"No se encontraron documentos .md en {carpeta}.")
    documentos = []
    for archivo in archivos:
        texto = archivo.read_text(encoding="utf-8-sig")
        if not texto.strip():
            raise ValueError(f"El documento {archivo.name} está vacío.")
        documentos.append({"source": archivo.name, "text": texto})
    return documentos


def cargar_metadatos_corpus(archivo):
    """Lee la versión y la vigencia definidas manualmente por documento."""
    metadatos = json.loads(archivo.read_text(encoding="utf-8-sig"))
    if not isinstance(metadatos, dict):
        raise ValueError("corpus_metadata.json debe contener un objeto por nombre de archivo.")

    for nombre, datos in metadatos.items():
        if not isinstance(datos, dict):
            raise ValueError(f"Los metadatos de {nombre} deben ser un objeto JSON.")
        version = datos.get("version")
        if type(version) is not int or version < 1:
            raise ValueError(f"La versión de {nombre} debe ser un entero positivo.")
        vigencia = datos.get("vigente_desde")
        if not isinstance(vigencia, str):
            raise ValueError(f"Falta vigente_desde para {nombre}; usá el formato AAAA-MM-DD.")
        try:
            fecha = date.fromisoformat(vigencia)
        except ValueError as error:
            raise ValueError(f"La vigencia de {nombre} debe ser una fecha válida en formato AAAA-MM-DD.") from error
        if fecha.isoformat() != vigencia:
            raise ValueError(f"La vigencia de {nombre} debe tener el formato AAAA-MM-DD.")
    return metadatos


def guardar_chunks(chunks, destino):
    """JSONL legible para inspeccionar los cortes y luego etiquetar evals."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as archivo:
        for chunk in chunks:
            archivo.write(json.dumps(chunk, ensure_ascii=False) + "\n")


# Los embeddings se preparan por separado en ingest/embeddings.py.
# Indexación: etapa posterior, todavía desactivada.
# def indexar_chunks(chunks, vectores, carpeta_db, coleccion, modelo):
#     """Reconstruye solo la colección seleccionada; conserva las demás."""
#     import chromadb
#
#     # Recibirá los vectores ya generados por la etapa de embeddings.
#     cliente = chromadb.PersistentClient(path=str(carpeta_db))
#     if coleccion in {item.name for item in cliente.list_collections()}:
#         cliente.delete_collection(coleccion)
#     indice = cliente.create_collection(
#         name=coleccion,
#         embedding_function=None,
#         configuration={"hnsw": {"space": "cosine"}},
#         metadata={"embedding_model": modelo, "tokenizer": "cl100k_base"},
#     )
#     for inicio in range(0, len(chunks), 100):
#         lote = chunks[inicio:inicio + 100]
#         indice.add(
#             ids=[chunk["id"] for chunk in lote],
#             documents=[chunk["text"] for chunk in lote],
#             # Chroma no admite valores null: se omiten los campos desconocidos.
#             metadatas=[{k: v for k, v in chunk["metadatos"].items() if v is not None} for chunk in lote],
#             embeddings=vectores[inicio:inicio + 100],
#         )
#     return indice.count()
#

def main():
    parser = argparse.ArgumentParser(description="Ingesta del corpus de Nubbix.")
    parser.add_argument("--strategy", choices=["sections", "fixed"], required=True)
    parser.add_argument("--chunk-size", type=int, default=120, help="Tokens por ventana fija (default: 120).")
    parser.add_argument("--overlap", type=int, default=30, help="Tokens compartidos entre ventanas fijas (default: 30).")
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus"))
    # parser.add_argument("--db-dir", type=Path, default=Path("data/chroma"))
    # parser.add_argument("--model", choices=["text-embedding-3-small", "text-embedding-3-large"], default="text-embedding-3-small")
    # parser.add_argument("--dry-run", action="store_true", help="Exporta chunks sin llamar a OpenAI ni modificar Chroma.")
    args = parser.parse_args()

    print(f"Corpus: {args.corpus_dir} | Estrategia: {args.strategy} | Chunk-size: {args.chunk_size} | Overlap: {args.overlap}")
    if args.strategy == "fixed" and (args.chunk_size <= 0 or not 0 <= args.overlap < args.chunk_size):
        parser.error("Se requiere chunk-size > 0 y 0 <= overlap < chunk-size.")
    if args.strategy == "sections":
        coleccion = "nubbix_sections"
    else:
        coleccion = f"nubbix_fixed_{args.chunk_size}_{args.overlap}"

    try:
        documentos = cargar_corpus(RAIZ / args.corpus_dir)
        # Esta fecha corresponde al documento, no al momento de generar el chunk.
        metadatos_corpus = cargar_metadatos_corpus(RAIZ / "data" / "corpus_metadata.json")
        chunks = []
        for documento in documentos:
            if documento["source"] not in metadatos_corpus:
                raise ValueError(f"Faltan los metadatos de {documento['source']} en data/corpus_metadata.json.")
            metadatos_documento = metadatos_corpus[documento["source"]]
            print(f"Procesando {documento['source']} ({len(documento['text'])} caracteres)...")
            partes = crear_chunks(
                documento["text"], documento["source"], args.strategy, args.chunk_size, args.overlap,
                version=metadatos_documento["version"],
                vigente_desde=metadatos_documento["vigente_desde"],
            )
            print(f"{documento['source']}: {len(partes)} chunks")
            chunks.extend(partes)
        if not chunks:
            raise ValueError("La estrategia no produjo chunks con contenido.")

        destino = RAIZ / "data" / "chunks" / f"{coleccion}.jsonl"
        guardar_chunks(chunks, destino)
        print(f"Total: {len(chunks)} chunks | Estrategia: {args.strategy}")
        print(f"Chunks exportados: {destino}")
        if len(chunks) < 20:
            print("Aviso: la consigna exige al menos 20 chunks con alguna de las dos estrategias.")
        print("Chunking terminado: los archivos JSONL están listos para revisar.")

        # Etapa posterior: generación de embeddings e indexación (desactivada).
        # if args.dry_run:
        #     print("Dry run terminado: sin llamadas a la API ni cambios en el índice.")
        #     return
        #
        # from dotenv import load_dotenv
        #
        # load_dotenv(RAIZ / ".env")
        # cantidad = indexar_chunks(chunks, vectores, RAIZ / args.db_dir, coleccion, args.model)
        # print(f"Índice persistido: {coleccion} | {cantidad} chunks | Modelo: {args.model}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
