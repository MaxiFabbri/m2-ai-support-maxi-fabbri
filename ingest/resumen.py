"""Resumen de cada ingesta para comparar estrategias y modelos."""

import json


def resumir_chunks(chunks):
    """Describe el corpus procesado y los tamaños medidos durante el chunking."""
    documentos = {}
    for chunk in chunks:
        metadatos = chunk["metadatos"]
        doc = metadatos["doc"]
        if doc not in documentos:
            documentos[doc] = {
                "doc": doc,
                "version": metadatos["version"],
                "hash_doc": metadatos["hash_doc"],
                "chunks": 0,
            }
        documentos[doc]["chunks"] += 1
    largos = [chunk["token_count"] for chunk in chunks]
    return {
        "documentos": list(documentos.values()),
        "cantidad_documentos": len(documentos),
        "chunks_generados": len(chunks),
        "tokens_chunks": {
            "tokenizador": "cl100k_base",
            # Incluye encabezados repetidos y solapamientos; no es el tamaño del corpus original.
            "total": sum(largos),
            "minimo": min(largos),
            "promedio": round(sum(largos) / len(largos), 2),
            "maximo": max(largos),
        },
    }


def guardar_resumen(resumen, archivo_npz):
    """Conserva un JSON por NPZ, sin sobrescribir resúmenes anteriores."""
    destino = archivo_npz.with_name(f"{archivo_npz.stem}_resumen.json")
    with destino.open("x", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, ensure_ascii=False, indent=2, allow_nan=False)
        archivo.write("\n")
    return destino


def mostrar_resumen(resumen, archivo_resumen):
    """Muestra las métricas principales; el JSON conserva el detalle."""
    embeddings = resumen["embeddings"]
    tiempos = resumen["tiempos_segundos"]
    tokens = resumen["tokens_chunks"]
    print("\nResumen de ingesta")
    print("-" * 60)
    print(f"Estrategia: {resumen['estrategia']} | Proveedor: {embeddings['proveedor']}")
    if resumen["parametros_chunking"]:
        parametros = resumen["parametros_chunking"]
        print(f"Chunk-size: {parametros['chunk_size']} | Overlap: {parametros['overlap']} (cl100k_base)")
    print(f"Modelo: {embeddings['modelo']}")
    print(f"Documentos: {resumen['cantidad_documentos']} | Chunks: {resumen['chunks_generados']} "
          f"| Registros en Chroma: {resumen['registros_chroma']}")
    print(f"Dimensiones: {embeddings['dimensiones']} | NPZ: {resumen['npz_bytes'] / 1024:.1f} KiB")
    print(f"Tokens por chunk (cl100k_base): mín. {tokens['minimo']} "
          f"| promedio {tokens['promedio']:.1f} | máx. {tokens['maximo']}")
    tokens_modelo = embeddings["tokens_modelo"]
    print(f"Ventana del modelo: {tokens_modelo['ventana']} tokens | "
          f"Truncados: {embeddings['chunks_truncados']}/{embeddings['vectores']} "
          f"({embeddings['porcentaje_truncados']:.1f}%)")
    if embeddings["proveedor"] == "local":
        print(f"Tokens por chunk (tokenizador local, con tokens especiales): mín. {tokens_modelo['minimo']} "
              f"| promedio {tokens_modelo['promedio']:.1f} | máx. {tokens_modelo['maximo']}")
    if embeddings["chunks_truncados"]:
        print("Aviso: esos vectores representan solo el inicio; NPZ y Chroma conservan el texto completo.")
    print(f"Tiempo total: {tiempos['total']:.2f} s | Chunking: {tiempos['chunking']:.2f} s "
          f"| Chroma: {tiempos['carga_chroma']:.2f} s")
    etapas = embeddings["tiempos_segundos"]
    print(f"Preparación del modelo: {etapas['preparacion_modelo']:.2f} s "
          f"| Vectores: {etapas['generacion_vectores']:.2f} s | NPZ: {etapas['guardado_npz']:.2f} s")
    costo = embeddings["costo_api_usd_estimado"]
    if embeddings["proveedor"] == "local":
        print("Costo de API: USD 0 (ejecución local; no incluye electricidad ni hardware).")
    else:
        print(f"Tokens informados por la API: {embeddings['tokens_api']}")
        if costo is None:
            print("Costo de API: no disponible (falta usage o tarifa en EMBEDDING_PRICES).")
        else:
            print(f"Costo estimado de API: USD {costo:.8f}")
    print(f"Colección: {resumen['coleccion']}")
    print(f"NPZ: {resumen['archivos']['npz']}")
    print(f"Resumen guardado: {archivo_resumen}")
