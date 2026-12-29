"""Grafica embeddings ya generados usando PCA, sin llamar a ningún proveedor.

Ejecutar desde la raíz:
python -m ingest.visualizar_embeddings data/indices/nubbix_sections_openai_text-embedding-3-small.npz

La varianza explicada mide la variación que conserva la proyección, no la
calidad del retrieval ni un porcentaje literal del significado de los textos.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Guardamos una imagen sin necesitar una ventana gráfica.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from src.compartido.rutas import RAIZ
from src.compartido.datos.indice import cargar_indice


def cargar_vectores(archivo):
    """Lee el NPZ y comprueba que sus vectores permitan una proyección PCA."""
    indice = cargar_indice(archivo)
    vectores = indice["vectores"]
    if vectores.shape[0] < 2 or vectores.shape[1] < 2:
        raise ValueError("PCA en dos dimensiones necesita al menos dos chunks y dos dimensiones.")

    modelo = indice["modelo"].item()
    if not isinstance(modelo, str) or not modelo.strip():
        raise ValueError("El NPZ debe indicar el modelo de embeddings.")
    if not np.isfinite(vectores).all():
        raise ValueError("Los embeddings deben contener solamente números finitos.")

    if np.all(vectores == vectores[0]):
        raise ValueError("Los vectores son idénticos: no hay variación para representar con PCA.")
    return indice


def proyectar_pca(vectores):
    """Reduce a dos componentes con SVD completa, sin usar aleatoriedad."""
    pca = PCA(n_components=2, svd_solver="full")
    coordenadas = pca.fit_transform(vectores)
    return coordenadas, pca.explained_variance_ratio_


def guardar_grafico(indice, coordenadas, varianza, destino):
    """Dibuja un punto por chunk y usa un color por documento."""
    metadatos = [json.loads(str(meta)) for meta in indice["metadatos"]]
    if any(not isinstance(meta, dict) for meta in metadatos):
        raise ValueError("Cada chunk del NPZ debe tener un objeto de metadatos.")
    documentos = [meta.get("doc", "Sin documento") for meta in metadatos]
    figura, eje = plt.subplots(figsize=(11, 7))

    for documento in sorted(set(documentos)):
        posiciones = [i for i, doc in enumerate(documentos) if doc == documento]
        eje.scatter(
            coordenadas[posiciones, 0], coordenadas[posiciones, 1],
            label=documento, s=75, alpha=0.85,
        )

    for numero, (x, y) in enumerate(coordenadas, start=1):
        eje.annotate(str(numero), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=9)

    modelo = indice["modelo"].item()
    cantidad, dimensiones = indice["vectores"].shape
    eje.set_title(f"PCA de embeddings\n{modelo} | {cantidad} chunks | {dimensiones} → 2 dimensiones")
    eje.set_xlabel(f"Componente principal 1 — varianza explicada: {varianza[0]:.1%}")
    eje.set_ylabel(f"Componente principal 2 — varianza explicada: {varianza[1]:.1%}")
    eje.set_aspect("equal", adjustable="datalim")
    eje.grid(alpha=0.2)
    eje.legend(title="Documento")
    figura.text(0.5, 0.055, f"Varianza explicada acumulada en 2D: {sum(varianza):.1%}", ha="center")
    figura.text(0.5, 0.025, "Los números identifican los chunks en el orden del archivo NPZ.", ha="center", fontsize=9)
    figura.tight_layout(rect=(0, 0.09, 1, 1))

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description="Grafica en 2D un NPZ de embeddings mediante PCA.")
    parser.add_argument("archivo", type=Path, help="NPZ con los embeddings ya generados.")
    args = parser.parse_args()
    raiz = RAIZ
    entrada = raiz / args.archivo
    destino = raiz / "data/figures" / f"{entrada.stem}_pca.png"
    if entrada.suffix.lower() != ".npz":
        parser.error("El archivo de entrada debe tener extensión .npz.")

    try:
        indice = cargar_vectores(entrada)
        vectores = indice["vectores"]
        coordenadas, varianza = proyectar_pca(vectores)
        guardar_grafico(indice, coordenadas, varianza, destino)
        print(f"Vectores: {len(vectores)} | Dimensiones originales: {len(vectores[0])}")
        print(f"Varianza explicada: PC1={varianza[0]:.1%}, PC2={varianza[1]:.1%}, total={sum(varianza):.1%}")
        print(f"Gráfico guardado: {destino}")
        print("Referencia de los números del gráfico:")
        for numero, id_ in enumerate(indice["ids"], start=1):
            print(f"{numero}: {id_}")
    except (OSError, ValueError, TypeError, EOFError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
