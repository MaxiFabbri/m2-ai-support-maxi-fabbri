"""Fusiona rankings por sus posiciones, sin usar los puntajes originales."""

from collections import defaultdict


def fusion_rrf(rankings, constante=60):
    """Recibe listas de IDs ordenadas y devuelve pares (ID, puntaje RRF)."""
    if type(constante) is not int or constante < 1:
        raise ValueError("La constante de RRF debe ser un entero mayor o igual que 1.")
    puntajes = defaultdict(float)
    for ranking in rankings:
        vistos = set()
        for posicion, id_ in enumerate(ranking, start=1):
            if not isinstance(id_, str) or not id_.strip():
                raise ValueError("Cada ranking debe contener IDs de texto no vacíos.")
            if id_ in vistos:
                raise ValueError("Un ID no puede repetirse dentro del mismo ranking.")
            vistos.add(id_)
            # Si aparece en ambos rankings, recibe un aporte de cada uno.
            puntajes[id_] += 1 / (constante + posicion)

    # Mayor puntaje primero. En un empate ordenamos alfabéticamente por ID.
    return sorted(puntajes.items(), key=lambda item: (-item[1], item[0]))
