"""Lectura de chunks y escritura JSONL compartidas por las etapas del proyecto."""

import json
from pathlib import Path


def cargar_chunks(archivo):
    """Lee chunks con o sin embeddings, valida su texto y conserva su orden."""
    chunks = []
    with Path(archivo).open(encoding="utf-8-sig") as entrada:
        for numero, linea in enumerate(entrada, start=1):
            if not linea.strip():
                continue
            try:
                chunk = json.loads(linea)
            except json.JSONDecodeError as error:
                raise ValueError(f"JSON inválido en la línea {numero}.") from error
            if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise ValueError(f"El chunk de la línea {numero} debe tener un campo text con contenido.")
            chunks.append(chunk)
    if not chunks:
        raise ValueError("El archivo no contiene chunks.")
    return chunks


def guardar_jsonl(registros, archivo):
    """Escribe un registro por línea y reemplaza el archivo de destino."""
    destino = Path(archivo)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as salida:
        for registro in registros:
            salida.write(json.dumps(registro, ensure_ascii=False, allow_nan=False) + "\n")
