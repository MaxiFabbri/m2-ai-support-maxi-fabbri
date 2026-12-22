"""Grafica embeddings ya generados usando PCA, sin llamar a ningún proveedor.

Ejecutar desde la raíz:
python -m src.visualizar_embeddings data/embeddings/nubbix_sections.jsonl

La varianza explicada mide la variación que conserva la proyección, no la
calidad del retrieval ni un porcentaje literal del significado de los textos.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Guardamos una imagen sin necesitar una ventana gráfica.
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.archivos_jsonl import cargar_chunks


def cargar_vectores(archivo):
    """Lee los chunks y comprueba que sus vectores sean comparables."""
    chunks = cargar_chunks(archivo)
    if len(chunks) < 2:
        raise ValueError("PCA en dos dimensiones necesita al menos dos chunks.")

    modelo = chunks[0].get("embedding_model")
    if not isinstance(modelo, str) or not modelo.strip():
        raise ValueError("Los chunks deben indicar su embedding_model.")

    vectores = []
    dimensiones = None
    for chunk in chunks:
        if chunk.get("embedding_model") != modelo:
            raise ValueError("No se deben mezclar embeddings de modelos diferentes.")
        vector = chunk.get("embedding")
        if not isinstance(vector, list) or len(vector) < 2:
            raise ValueError("Cada chunk debe tener un embedding con al menos dos dimensiones.")
        if not all(type(valor) in (int, float) and math.isfinite(valor) for valor in vector):
            raise ValueError("Los embeddings deben contener solamente números finitos.")
        if dimensiones is None:
            dimensiones = len(vector)
        elif len(vector) != dimensiones:
            raise ValueError("Todos los vectores deben tener la misma cantidad de dimensiones.")
        vectores.append(vector)

    if all(vector == vectores[0] for vector in vectores[1:]):
        raise ValueError("Los vectores son idénticos: no hay variación para representar con PCA.")
    return chunks, vectores


def proyectar_pca(vectores):
    """Reduce a dos componentes con SVD completa, sin usar aleatoriedad."""
    pca = PCA(n_components=2, svd_solver="full")
    coordenadas = pca.fit_transform(vectores)
    return coordenadas, pca.explained_variance_ratio_


def guardar_grafico(chunks, coordenadas, varianza, destino):
    """Dibuja un punto por chunk y usa un color por documento."""
    documentos = [chunk.get("metadatos", {}).get("doc", "Sin documento") for chunk in chunks]
    figura, eje = plt.subplots(figsize=(11, 7))

    for documento in sorted(set(documentos)):
        posiciones = [i for i, doc in enumerate(documentos) if doc == documento]
        eje.scatter(
            coordenadas[posiciones, 0], coordenadas[posiciones, 1],
            label=documento, s=75, alpha=0.85,
        )

    for numero, (x, y) in enumerate(coordenadas, start=1):
        eje.annotate(str(numero), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=9)

    modelo = chunks[0]["embedding_model"]
    dimensiones = len(chunks[0]["embedding"])
    eje.set_title(f"PCA de embeddings\n{modelo} | {len(chunks)} chunks | {dimensiones} → 2 dimensiones")
    eje.set_xlabel(f"Componente principal 1 — varianza explicada: {varianza[0]:.1%}")
    eje.set_ylabel(f"Componente principal 2 — varianza explicada: {varianza[1]:.1%}")
    eje.set_aspect("equal", adjustable="datalim")
    eje.grid(alpha=0.2)
    eje.legend(title="Documento")
    figura.text(0.5, 0.055, f"Varianza explicada acumulada en 2D: {sum(varianza):.1%}", ha="center")
    figura.text(0.5, 0.025, "Los números identifican los chunks en el orden del archivo JSONL.", ha="center", fontsize=9)
    figura.tight_layout(rect=(0, 0.09, 1, 1))

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description="Grafica en 2D un JSONL de embeddings mediante PCA.")
    parser.add_argument("archivo", type=Path, help="JSONL con los embeddings ya generados.")
    parser.add_argument("--output", type=Path, help="Imagen de salida; por defecto data/figures/<nombre>_pca.png.")
    args = parser.parse_args()
    raiz = Path(__file__).resolve().parents[1]
    entrada = raiz / args.archivo
    destino = raiz / args.output if args.output else raiz / "data/figures" / f"{entrada.stem}_pca.png"
    if entrada.resolve() == destino.resolve():
        parser.error("La salida debe ser distinta del archivo original de embeddings.")

    try:
        chunks, vectores = cargar_vectores(entrada)
        coordenadas, varianza = proyectar_pca(vectores)
        guardar_grafico(chunks, coordenadas, varianza, destino)
        print(f"Vectores: {len(vectores)} | Dimensiones originales: {len(vectores[0])}")
        print(f"Varianza explicada: PC1={varianza[0]:.1%}, PC2={varianza[1]:.1%}, total={sum(varianza):.1%}")
        print(f"Gráfico guardado: {destino}")
        print("Referencia de los números del gráfico:")
        for numero, chunk in enumerate(chunks, start=1):
            print(f"{numero}: {chunk.get('id', 'Sin ID')}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
