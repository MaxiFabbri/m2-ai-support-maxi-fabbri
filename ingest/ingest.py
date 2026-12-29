"""Ejecutar desde la raíz: python -m ingest.ingest --strategy fixed."""

import argparse
import json
from datetime import date
from pathlib import Path

from src.compartido.rutas import RAIZ
from ingest.chunking import crear_chunks
from src.compartido.datos.archivos_jsonl import guardar_jsonl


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


def procesar_corpus(carpeta, strategy, chunk_size=120, overlap=30):
    """Genera el JSONL de chunks del corpus y devuelve su ruta."""
    if strategy not in ("sections", "fixed"):
        raise ValueError("La estrategia debe ser sections o fixed.")
    if strategy == "fixed" and (chunk_size <= 0 or not 0 <= overlap < chunk_size):
        raise ValueError("Se requiere chunk-size > 0 y 0 <= overlap < chunk-size.")
    print(f"Corpus: {carpeta} | Estrategia: {strategy} | Chunk-size: {chunk_size} | Overlap: {overlap}")
    if strategy == "sections":
        nombre = "nubbix_sections"
    else:
        nombre = f"nubbix_fixed_{chunk_size}_{overlap}"

    documentos = cargar_corpus(RAIZ / Path(carpeta))
    # Esta fecha corresponde al documento, no al momento de generar el chunk.
    metadatos_corpus = cargar_metadatos_corpus(RAIZ / "data" / "corpus_metadata.json")
    chunks = []
    for documento in documentos:
        if documento["source"] not in metadatos_corpus:
            raise ValueError(f"Faltan los metadatos de {documento['source']} en data/corpus_metadata.json.")
        metadatos_documento = metadatos_corpus[documento["source"]]
        print(f"Procesando {documento['source']} ({len(documento['text'])} caracteres)...")
        partes = crear_chunks(
            documento["text"], documento["source"], strategy, chunk_size, overlap,
            version=metadatos_documento["version"],
            vigente_desde=metadatos_documento["vigente_desde"],
        )
        print(f"{documento['source']}: {len(partes)} chunks")
        chunks.extend(partes)
    if not chunks:
        raise ValueError("La estrategia no produjo chunks con contenido.")

    destino = RAIZ / "data" / "chunks" / f"{nombre}.jsonl"
    guardar_jsonl(chunks, destino)
    print(f"Total: {len(chunks)} chunks | Estrategia: {strategy}")
    print(f"Chunks exportados: {destino}")
    if len(chunks) < 20:
        print("Aviso: la consigna exige al menos 20 chunks con alguna de las dos estrategias.")
    return destino


def main():
    parser = argparse.ArgumentParser(description="Genera los chunks del corpus de Nubbix.")
    parser.add_argument("--strategy", choices=["sections", "fixed"], required=True)
    parser.add_argument("--chunk-size", type=int, default=120, help="Tokens por ventana fija (default: 120).")
    parser.add_argument("--overlap", type=int, default=30, help="Tokens compartidos entre ventanas fijas (default: 30).")
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus"))
    args = parser.parse_args()

    try:
        procesar_corpus(args.corpus_dir, args.strategy, args.chunk_size, args.overlap)
        print("Chunking terminado: los archivos JSONL están listos para revisar.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
