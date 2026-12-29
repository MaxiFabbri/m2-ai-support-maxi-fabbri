"""Pre-filtro y post-filtro por metadatos, usando la sintaxis where de Chroma.

Ejemplo con una colección ya abierta:
filtro = {"doc": "it_manual"}
pre = prefiltrar(pregunta, coleccion, filtro, k=5)
sin_filtro = buscar_vectorial(pregunta, coleccion, k=5)
post = postfiltrar(sin_filtro, coleccion, filtro)
"""

from src.rag.busqueda.buscar_chroma import buscar_vectorial


def prefiltrar(pregunta, coleccion, filtro, k=5, buscador=buscar_vectorial, **opciones):
    """Aplica where antes de buscar y elegir el top-k.

    buscador puede ser buscar_vectorial, buscar_bm25 o buscar_hibrida.
    opciones permite pasar sus parámetros, por ejemplo candidatos=20.
    Devuelve hasta k resultados que cumplen el filtro.
    """
    return buscador(pregunta, coleccion, k=k, where=filtro, **opciones)


def postfiltrar(resultados, coleccion, filtro):
    """Descarta del ranking recibido los chunks que no cumplen el filtro.

    Conserva el orden, textos y puntajes originales. No busca reemplazos.
    Para comparar con el pre-filtro, pasá el top-k obtenido sin filtro.
    """
    if filtro is None:
        return list(resultados)
    if not resultados:
        return []

    # get solo comprueba metadatos entre los IDs ya recuperados. No realiza
    # una búsqueda de similitud ni genera embeddings. Así usamos exactamente
    # los mismos operadores y reglas de Chroma que en el pre-filtro.
    seleccion = coleccion.get(
        ids=[chunk["id"] for chunk in resultados],
        where=filtro,
        include=[],
    )
    ids_validos = set(seleccion["ids"])
    return [chunk for chunk in resultados if chunk["id"] in ids_validos]
