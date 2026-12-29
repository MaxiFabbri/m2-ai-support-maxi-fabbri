"""BM25 sobre textos: tokenización, estadísticas del corpus y puntajes."""

import math
import re
import unicodedata
from collections import Counter


STOP = set("""al algo como con cual cuales cuando cuanto cuanta cuantos de del desde donde el ella ellos en entre
era es esa ese eso esta estas este esto estos fue ha hay la las le les lo los me mi mis muy mas nos o para pero por
porque que se si sin sobre su sus te tengo tiene tu un una uno unos unas y ya yo e u puedo puede hace tan""".split())


def tokenizar(texto):
    """Minúsculas, sin tildes ni puntuación; conserva letras y números útiles."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(caracter for caracter in texto if not unicodedata.combining(caracter))
    return [palabra for palabra in re.findall(r"[a-z0-9]+", texto) if palabra not in STOP]


class BM25:
    def __init__(self, textos, k1=1.5, b=0.75):
        if not textos or any(not isinstance(texto, str) for texto in textos):
            raise ValueError("BM25 necesita una lista no vacía de textos.")
        if not math.isfinite(k1) or k1 < 0:
            raise ValueError("k1 debe ser un número finito mayor o igual que cero.")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b debe estar entre 0 y 1.")
        self.k1 = k1
        self.b = b
        # Un Counter por chunk: palabra -> cantidad de apariciones.
        self.docs = [Counter(tokenizar(texto)) for texto in textos]
        self.N = len(self.docs)
        self.largos = [sum(doc.values()) for doc in self.docs]
        self.promedio = sum(self.largos) / self.N
        # Iterar las claves del Counter cuenta cada palabra una vez por chunk.
        self.df = Counter(termino for doc in self.docs for termino in doc)

    def idf(self, termino):
        """Más peso para palabras que aparecen en menos chunks."""
        frecuencia_documentos = self.df[termino]
        return math.log(1 + (self.N - frecuencia_documentos + 0.5) / (frecuencia_documentos + 0.5))

    def puntajes(self, pregunta):
        """Un puntaje por chunk, en el mismo orden que los textos de entrada."""
        puntajes = [0.0] * self.N
        if self.promedio == 0:
            return puntajes

        # Cada palabra de la pregunta aporta una sola vez, aunque se repita.
        for termino in sorted(set(tokenizar(pregunta))):
            if self.df[termino] == 0:
                continue
            peso = self.idf(termino)
            for posicion, doc in enumerate(self.docs):
                frecuencia = doc[termino]
                if frecuencia == 0:
                    continue
                # b controla cuánto ajustamos por la longitud del chunk.
                ajuste_largo = 1 - self.b + self.b * self.largos[posicion] / self.promedio
                # k1 controla la saturación: repetir no suma de forma lineal.
                aporte = frecuencia * (self.k1 + 1) / (frecuencia + self.k1 * ajuste_largo)
                puntajes[posicion] += peso * aporte
        return puntajes
