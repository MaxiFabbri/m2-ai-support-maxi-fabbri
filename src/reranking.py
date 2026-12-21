"""Reordena candidatos existentes con un cross-encoder local."""

import math

import numpy as np


MODELO_RERANK = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class ReRankerLocal:
    def __init__(self, modelo=MODELO_RERANK, max_length=512):
        if not isinstance(modelo, str) or not modelo.strip():
            raise ValueError("Indicá un modelo de re-ranking.")
        if type(max_length) is not int or max_length <= 0:
            raise ValueError("max-length debe ser un entero mayor que cero.")
        # Se carga una vez por instancia, no por pregunta ni por candidato.
        from sentence_transformers import CrossEncoder

        self.nombre_modelo = modelo
        self.max_length = max_length
        self.modelo = CrossEncoder(modelo, device="cpu", token=False)
        limite = self.modelo.tokenizer.model_max_length
        if max_length > limite:
            raise ValueError(f"El tokenizer del cross-encoder admite como máximo {limite} tokens.")
        self.modelo.max_seq_length = max_length

    def reordenar(self, pregunta, candidatos, k=5):
        """Puntúa todos los pares y devuelve el top-k sin modificar los originales."""
        if not isinstance(pregunta, str) or not pregunta.strip():
            raise ValueError("La pregunta no puede estar vacía.")
        if type(k) is not int or k <= 0:
            raise ValueError("k debe ser un entero mayor que cero.")
        if not candidatos:
            return []
        if any(not isinstance(chunk.get("texto"), str) or not chunk["texto"].strip() for chunk in candidatos):
            raise ValueError("Cada candidato debe tener un campo texto con contenido.")

        pares = [(pregunta.strip(), chunk["texto"].strip()) for chunk in candidatos]
        # La ventana incluye pregunta, chunk y tokens especiales del par.
        largos = [
            len(self.modelo.tokenizer(
                consulta, texto, add_special_tokens=True, truncation=False, verbose=False,
            )["input_ids"])
            for consulta, texto in pares
        ]
        cortados = sum(largo > self.max_length for largo in largos)
        print(f"Ventana del cross-encoder: {self.max_length} tokens por par | Pares que se truncarán: {cortados}/{len(pares)}")

        # Una llamada puntúa todos los candidatos. No genera embeddings.
        puntajes = np.asarray(self.modelo.predict(
            pares, show_progress_bar=False, convert_to_numpy=True,
        ))
        if puntajes.ndim != 1 or len(puntajes) != len(candidatos):
            raise ValueError("El cross-encoder debe devolver un puntaje por candidato.")
        if not all(math.isfinite(float(valor)) for valor in puntajes):
            raise ValueError("Los puntajes de re-ranking deben ser números finitos.")

        # Mayor puntaje primero; ante un empate, conserva el orden híbrido.
        orden = np.argsort(-puntajes, kind="stable")[:k]
        return [
            {
                **candidatos[i],
                "puntaje_rerank": float(puntajes[i]),
                "posicion_original": int(i) + 1,
            }
            for i in orden
        ]
