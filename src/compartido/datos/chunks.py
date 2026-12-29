"""Hashes y validaciones comunes de chunks, sin modificar los registros."""

import hashlib
import math


def calcular_hash(texto):
    """Usa el texto exacto en UTF-8 y conserva los 12 caracteres actuales."""
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:12]


def validar_chunks(chunks, *, exigir_hash=True):
    """Valida los chunks y devuelve los registros originales por ID.

    Los registros antiguos pueden no tener hash_chunk si exigir_hash=False.
    Si el hash está presente, siempre debe coincidir con el texto. No se
    agrega el hash faltante ni se cambian los metadatos recibidos.
    """
    por_id = {}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Cada chunk debe ser un objeto con ID, texto y metadatos.")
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
        hash_texto = calcular_hash(texto)
        hash_guardado = meta.get("hash_chunk") if exigir_hash else meta.get("hash_chunk", hash_texto)
        if hash_guardado != hash_texto:
            raise ValueError(f"El hash_chunk de {id_} no coincide con su texto.")
        por_id[id_] = chunk
    return por_id
