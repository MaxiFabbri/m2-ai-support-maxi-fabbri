"""Dos estrategias de chunking. El tamaño fijo se mide en tokens cl100k_base."""

import hashlib
import re
from pathlib import Path

import tiktoken


def leer_secciones(texto):
    """Identifica encabezados Markdown y conserva su jerarquía y posición."""
    encabezados = list(re.finditer(r"(?m)^(#{1,6})[ \t]+(.+?)[ \t]*$", texto))
    secciones = []
    jerarquia = []
    numeracion = [0] * 5  # Contadores para encabezados de nivel 2 a 6.

    # Conservamos también un posible texto introductorio sin encabezados.
    fin_intro = encabezados[0].start() if encabezados else len(texto)
    if texto[:fin_intro].strip():
        secciones.append({
            "inicio": 0, "fin": fin_intro, "titulo": "Introducción",
            "codigo": "0", "encabezado": "Introducción",
            "texto": texto[:fin_intro].strip(), "tiene_contenido": True,
        })

    for numero, encabezado in enumerate(encabezados):
        nivel = len(encabezado.group(1))
        titulo = encabezado.group(2).strip().rstrip("#").strip()
        if nivel == 1:
            codigo = "0"  # Encabezado general del documento.
            numeracion = [0] * 5
        else:
            numeracion[nivel - 2] += 1
            numeracion[nivel - 1:] = [0] * (6 - nivel)
            codigo = ".".join(str(n) for n in numeracion[:nivel - 1] if n)
        # Si el autor ya numeró el título, respetamos ese identificador.
        numero_explicito = re.match(r"^(\d+(?:\.\d+)*)(?:[.)]?[ \t]+|$)", titulo)
        if numero_explicito:
            codigo = numero_explicito.group(1)
        jerarquia = [item for item in jerarquia if item[0] < nivel]
        jerarquia.append((nivel, titulo, encabezado.group().strip()))
        fin = encabezados[numero + 1].start() if numero + 1 < len(encabezados) else len(texto)
        bloque = texto[encabezado.start():fin].strip()
        padres = "\n".join(item[2] for item in jerarquia[:-1])
        secciones.append({
            "inicio": encabezado.start(),
            "fin": fin,
            "titulo": " > ".join(item[1] for item in jerarquia),
            "codigo": codigo,
            "encabezado": titulo,
            "texto": f"{padres}\n\n{bloque}".strip(),
            "tiene_contenido": bool(texto[encabezado.end():fin].strip()),
        })
    return secciones


def ventanas_fijas(texto, tamano, solapamiento, codificador):
    """Devuelve ventanas y sus posiciones en el texto original."""
    if tamano <= 0 or not 0 <= solapamiento < tamano:
        raise ValueError("Se requiere chunk-size > 0 y 0 <= overlap < chunk-size.")

    tokens = codificador.encode(texto, disallowed_special=())
    inicio = 0
    print(f"Tokenizando fijos {len(tokens)} tokens en ventanas de {tamano} con solapamiento {solapamiento}.")
    while inicio < len(tokens):
        fin = min(inicio + tamano, len(tokens))
        # Un token puede contener solo parte de un carácter (acentos, emojis).
        # Ajustamos el corte para no introducir caracteres de reemplazo.
        while fin > inicio:
            try:
                contenido = codificador.decode(tokens[inicio:fin], errors="strict")
                break
            except UnicodeDecodeError:
                fin -= 1
        if fin == inicio:
            raise ValueError("chunk-size es demasiado pequeño para conservar un carácter completo.")

        inicio_texto = len(codificador.decode(tokens[:inicio], errors="strict"))
        yield inicio_texto, inicio_texto + len(contenido), contenido
        if fin == len(tokens):
            break

        siguiente = max(inicio + 1, fin - solapamiento)
        while siguiente < fin:
            try:
                codificador.decode(tokens[:siguiente], errors="strict")
                break
            except UnicodeDecodeError:
                siguiente += 1
        inicio = siguiente


def crear_chunks(texto, source, strategy, chunk_size=120, overlap=30, *, version, vigente_desde):
    """Copia en cada chunk la versión y vigencia recibidas del documento."""
    print(f"Creando chunks para {source} con estrategia {strategy}.")
    if strategy not in {"sections", "fixed"}:
        raise ValueError("La estrategia debe ser sections o fixed.")

    codificador = tiktoken.get_encoding("cl100k_base")
    secciones = leer_secciones(texto)
    encabezado_doc = re.search(r"(?m)^#[ \t]+(.+?)[ \t]*$", texto)
    titulo_doc = encabezado_doc.group(1).strip().rstrip("#").strip() if encabezado_doc else Path(source).stem
    hash_doc = hashlib.sha256(texto.encode("utf-8")).hexdigest()[:12]
    partes = []

    if strategy == "sections":
        for seccion in secciones:
            print(f"Sección {seccion['titulo']} ({seccion['inicio']}:{seccion['fin']}) | Contenido: {len(seccion['texto'])} caracteres | Tiene contenido: {seccion['tiene_contenido']}")
            if seccion["tiene_contenido"]:
                partes.append((seccion["texto"], seccion["codigo"], seccion["encabezado"]))
    else:
        for inicio, fin, contenido in ventanas_fijas(texto, chunk_size, overlap, codificador):
            relacionadas = [s for s in secciones if s["inicio"] < fin and s["fin"] > inicio and s["tiene_contenido"]]
            codigos = " | ".join(s["codigo"] for s in relacionadas) or "0"
            titulos = " | ".join(s["encabezado"] for s in relacionadas) or titulo_doc
            if contenido.strip():
                partes.append((contenido, codigos, titulos))
        configuracion = f"fixed-{chunk_size}-{overlap}"

    chunks = []
    ids = set()
    for numero, (contenido, seccion, titulo) in enumerate(partes):
        if not contenido.strip():
            continue
        metadatos = {
            "doc": Path(source).stem,
            "titulo_doc": titulo_doc,
            "version": version,
            "vigente_desde": vigente_desde,
            "hash_doc": hash_doc,
            "estrategia": "seccion" if strategy == "sections" else "fijo",
            "seccion": seccion,
            "titulo": titulo,
            "parte": "1/1" if strategy == "sections" else f"{numero + 1}/{len(partes)}",
        }
        if strategy == "sections":
            # Vinculamos el ID al número de sección, como en el notebook.
            chunk_id = f"{metadatos['doc']}#{seccion}"
        else:
            chunk_id = f"{source}::{configuracion}::{numero:03d}"
        if chunk_id in ids:
            raise ValueError(f"ID de chunk repetido: {chunk_id}. Revisá la numeración de las secciones de {source}.")
        ids.add(chunk_id)

        chunk = {
            "id": chunk_id,
            "text": contenido,
            "token_count": len(codificador.encode(contenido, disallowed_special=())),
            "metadatos": metadatos,
        }
        if strategy == "fixed":
            chunk.update(chunk_size=chunk_size, overlap=overlap)
        chunks.append(chunk)
    return chunks
