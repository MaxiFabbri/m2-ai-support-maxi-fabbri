"""Embeddings locales con Sentence Transformers, sin llamadas a una API."""


class LocalProvider:
    def __init__(self, modelo, max_seq_length=128):
        # Solo se importa y carga al elegir el proveedor local.
        from sentence_transformers import SentenceTransformer

        if max_seq_length <= 0:
            raise ValueError("max-seq-length debe ser mayor que cero.")
        self.modelo = SentenceTransformer(modelo, token=False, device="cpu")
        limite = self.modelo[0].auto_model.config.max_position_embeddings
        if max_seq_length > limite:
            raise ValueError(f"Este modelo admite como máximo {limite} tokens de entrada.")
        self.modelo.max_seq_length = max_seq_length

    def contar_tokens(self, textos):
        """Cuenta sin truncar e incluye los tokens especiales del modelo."""
        return [
            len(self.modelo.tokenizer.encode(
                texto, add_special_tokens=True, truncation=False, verbose=False,
            ))
            for texto in textos
        ]

    def embed(self, textos):
        """Devuelve un vector normalizado por texto, manteniendo el orden."""
        vectores = self.modelo.encode(
            textos, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectores.tolist()
