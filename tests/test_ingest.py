"""Comprobaciones locales sin llamadas a APIs ni dependencias de testing."""

import tempfile
import unittest
from pathlib import Path
# from unittest.mock import patch  # Para la futura prueba de indexación.

# import chromadb
import tiktoken

from ingest.chunking import crear_chunks, ventanas_fijas
from ingest.ingest import RAIZ, cargar_corpus
# from ingest.ingest import indexar_chunks


class ChunkingTests(unittest.TestCase):
    def test_secciones_conservan_contexto_y_contenido(self):
        texto = "# Manual\n\n## Accesos\nPedir permiso.\n\n### Admin\nDoble aprobación.\n"
        chunks = crear_chunks(texto, "manual.md", "sections")
        self.assertEqual(len(chunks), 2)
        self.assertIn("# Manual", chunks[1]["text"])
        self.assertIn("## Accesos", chunks[1]["text"])
        self.assertIn("Doble aprobación.", chunks[1]["text"])
        self.assertEqual(chunks[1]["metadatos"]["seccion"], "1.1")
        self.assertEqual(chunks[1]["metadatos"]["titulo"], "Admin")
        self.assertEqual(chunks[1]["metadatos"]["titulo_doc"], "Manual")

    def test_ventanas_cubren_texto_y_respetan_solapamiento(self):
        texto = "La política de capacitación tiene límites y documentación. " * 12
        enc = tiktoken.get_encoding("cl100k_base")
        ventanas = list(ventanas_fijas(texto, 25, 5, enc))
        reconstruido = ""
        cubierto = 0
        for inicio, fin, contenido in ventanas:
            self.assertEqual(contenido, texto[inicio:fin])
            self.assertLessEqual(len(enc.encode(contenido)), 25)
            self.assertLessEqual(inicio, cubierto)
            reconstruido += texto[max(cubierto, inicio):fin]
            cubierto = fin
        self.assertEqual(reconstruido, texto)
        for anterior, siguiente in zip(ventanas, ventanas[1:]):
            solapado = texto[siguiente[0]:anterior[1]]
            self.assertEqual(len(enc.encode(solapado)), 5)

    def test_unicode_y_parametros_invalidos(self):
        texto = "áéíóú 🙂🚀 漢字 " * 10
        enc = tiktoken.get_encoding("cl100k_base")
        ventanas = list(ventanas_fijas(texto, 10, 3, enc))
        self.assertTrue(all(contenido == texto[inicio:fin] for inicio, fin, contenido in ventanas))
        self.assertTrue(all("\ufffd" not in contenido for _, _, contenido in ventanas))
        for tamano, overlap in [(0, 0), (10, -1), (10, 10), (10, 20)]:
            with self.subTest(tamano=tamano, overlap=overlap), self.assertRaises(ValueError):
                list(ventanas_fijas(texto, tamano, overlap, enc))

    def test_corpus_real_ids_metadatos_y_minimo_de_chunks(self):
        documentos = cargar_corpus(RAIZ / "data/corpus")
        cantidades = {}
        for strategy in ["sections", "fixed"]:
            chunks = []
            for doc in documentos:
                partes = crear_chunks(doc["text"], doc["source"], strategy)
                self.assertEqual(partes, crear_chunks(doc["text"], doc["source"], strategy))
                chunks.extend(partes)
            cantidades[strategy] = len(chunks)
            self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
            self.assertTrue(all(c["metadatos"]["seccion"] for c in chunks))
        self.assertGreaterEqual(max(cantidades.values()), 20)

    def test_metadatos_documentales_y_numeracion_explicita(self):
        texto = "# Política de Asientos\n## 1.2 Asientos con cargo\nSe cobra un adicional."
        chunk = crear_chunks(texto, "POL-AS-01.md", "sections")[0]
        meta = chunk["metadatos"]
        self.assertEqual(set(meta), {"doc", "titulo_doc", "hash_doc", "estrategia", "seccion", "titulo", "parte"})
        self.assertEqual(meta["doc"], "POL-AS-01")
        self.assertEqual(meta["seccion"], "1.2")
        self.assertEqual(meta["titulo"], "1.2 Asientos con cargo")
        self.assertEqual(meta["parte"], "1/1")
        self.assertEqual(chunk["token_count"], len(tiktoken.get_encoding("cl100k_base").encode(chunk["text"])))
        repetido = crear_chunks(texto, "POL-AS-01.md", "sections")[0]["metadatos"]
        self.assertEqual(meta["hash_doc"], repetido["hash_doc"])
        modificado = crear_chunks(texto + " Otra condición.", "POL-AS-01.md", "sections")[0]
        self.assertNotEqual(meta["hash_doc"], modificado["metadatos"]["hash_doc"])

    def test_ventanas_metadatos_de_secciones_y_partes(self):
        texto = "# Manual\n## Primera\nUno.\n## Segunda\nDos."
        chunks = crear_chunks(texto, "manual.md", "fixed", chunk_size=12, overlap=3)
        self.assertTrue(any(c["metadatos"]["seccion"] == "1 | 2" for c in chunks))
        for numero, chunk in enumerate(chunks, start=1):
            self.assertEqual(chunk["metadatos"]["parte"], f"{numero}/{len(chunks)}")
            self.assertEqual(chunk["metadatos"]["estrategia"], "fijo")
            self.assertEqual(chunk["metadatos"]["hash_doc"], chunks[0]["metadatos"]["hash_doc"])

    def test_corpus_vacio_o_documento_vacio_falla(self):
        with tempfile.TemporaryDirectory() as temporal:
            carpeta = Path(temporal)
            with self.assertRaises(ValueError):
                cargar_corpus(carpeta)
            (carpeta / "vacio.md").write_text(" ", encoding="utf-8")
            with self.assertRaises(ValueError):
                cargar_corpus(carpeta)


# class IndiceTests(unittest.TestCase):
#     def test_persistencia_reconstruccion_y_separacion(self):
#         chunks = crear_chunks("# Manual\n## A\nUno.\n## B\nDos.", "manual.md", "sections")
#         # Chroma mantiene archivos abiertos en Windows hasta terminar el proceso.
#         with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporal:
#             carpeta = Path(temporal)
#             with patch("ingest.ingest.generar_embeddings", side_effect=lambda partes, modelo: [[1.0, float(i + 1)] for i, _ in enumerate(partes)]):
#                 self.assertEqual(indexar_chunks(chunks, carpeta, "prueba_sections", "modelo_prueba"), 2)
#                 indexar_chunks(chunks, carpeta, "prueba_fixed", "modelo_prueba")
#                 self.assertEqual(indexar_chunks(chunks[:1], carpeta, "prueba_sections", "modelo_prueba"), 1)
#             cliente = chromadb.PersistentClient(path=str(carpeta))
#             secciones = cliente.get_collection("prueba_sections", embedding_function=None)
#             self.assertEqual(secciones.get()["ids"], [chunks[0]["id"]])
#             self.assertEqual(secciones.get()["documents"], [chunks[0]["text"]])
#             self.assertEqual(cliente.get_collection("prueba_fixed").count(), 2)
#             with patch("ingest.ingest.generar_embeddings", side_effect=ValueError("API no disponible")):
#                 with self.assertRaises(ValueError):
#                     indexar_chunks(chunks, carpeta, "prueba_sections", "modelo_prueba")
#             self.assertEqual(secciones.count(), 1)
#

if __name__ == "__main__":
    unittest.main()
