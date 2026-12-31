# Nubbix Assist — Proyecto integrador M2

Asistente de conocimiento interno desarrollado para el módulo 2 del curso
AI Engineer de Henry. Usa RAG: recupera información de documentos internos
y la utiliza como contexto para generar respuestas con citas.

Se organiza en tres partes: preparación del corpus (`ingest/`), búsqueda y
respuesta (`src/rag/`) y evaluación (`evals/` y `src/evaluacion/`).

## Corpus

Los documentos originales se encuentran en `data/corpus/`:

| Documento | Contenido |
| --- | --- |
| `finance_processes.md` | Procesos de finanzas y compras. |
| `hr_policies.md` | Políticas de Recursos Humanos. |
| `it_manual.md` | Procedimientos y soporte de TI. |

La versión y la vigencia se definen en `data/corpus_metadata.json`.

## Preparación para la ingesta

Desde la raíz del proyecto, con el entorno virtual activado:

```powershell
python -m pip install -r requirements.txt
```

Configurá `.env` a partir de `.env.example`: `OPENAI_API_KEY`,
`OPENAI_EMBEDDING_MODEL_ID` y `LOCAL_EMBEDDING_MODEL_ID` según el proveedor.
El modelo local corre en CPU y se descarga la primera vez.

`config/config.toml` define el proveedor predeterminado, la ventana local
(actualmente **256 tokens**) y las tarifas para estimar costos.

## Proceso de ingesta

```mermaid
flowchart TD
    A["Markdown del corpus + corpus_metadata.json"] --> B["Chunking: sections o fixed"]
    B --> C["JSONL de chunks: texto, tokens y metadatos"]
    C --> D["Embeddings: modelo local u OpenAI"]
    D --> E["NPZ: vectores, IDs, textos, metadatos y configuración"]
    E --> F["Colección persistente en Chroma"]
    F --> G["Resumen en consola y JSON"]
```

`ingest/pipeline.py` encadena las etapas. Durante el chunking se generan los
metadatos de documento, versión, vigencia, sección, estrategia y hashes
(`hash_doc` y `hash_chunk`). Chroma recibe los vectores del NPZ sin regenerarlos.

### Estrategias de chunking

- `sections`: un chunk por bloque de encabezados Markdown, con sus encabezados
  padres. Incluye el encabezado general como sección `0` y no subdivide bloques largos.
- `fixed`: ventanas de tokens `cl100k_base`, con tamaño y solapamiento configurables
  mediante `--chunk-size` y `--overlap` (valores iniciales: 120 y 30).

Usamos `cl100k_base` como contador común para el chunking. Después, cada modelo
tokeniza el texto con su propio tokenizador para generar embeddings. Así podemos
reutilizar el mismo JSONL entre modelos, sin adaptar los cortes para cada uno,
y compararlos sobre textos idénticos. En este corpus, las diferencias de conteo
no provocan truncamiento con las ventanas elegidas; ese límite se controla
con el tokenizador de cada modelo.

### Ejecutar las cuatro configuraciones

Desde la raíz, ejecutá de a uno. Cada comando procesa el corpus completo hasta Chroma.

```powershell
# Modelo local, por secciones (ventana actual: 256 tokens)
python -m ingest --strategy sections --provider local

# Modelo local, tamaño fijo de 120 tokens y solapamiento de 30
python -m ingest --strategy fixed --chunk-size 120 --overlap 30 --provider local

# OpenAI, por secciones
python -m ingest --strategy sections --provider openai

# OpenAI, tamaño fijo de 120 tokens y solapamiento de 30
python -m ingest --strategy fixed --chunk-size 120 --overlap 30 --provider openai
```

Los comandos locales usan la ventana vigente de `config.toml`. La colección
`fixed` de la tabla conserva su ventana de 128; repetirla ahora usaría 256.

### Archivos y colecciones generados

| Ubicación | Contenido |
| --- | --- |
| `data/chunks/` | JSONL con textos, tokens y metadatos, compartido entre modelos de igual estrategia y parámetros. |
| `data/indices/` | Un NPZ por ingesta y su archivo `<nombre_del_npz>_resumen.json`. |
| `data/chroma/` | Colecciones persistentes separadas por estrategia, proveedor, modelo y ventana local. |
| `data/figures/` | Gráficos PNG de los embeddings proyectados a dos dimensiones. |

La colección toma el nombre del NPZ. Las repeticiones conservan los índices
anteriores con sufijos `_v2`, `_v3`, etc.; el JSONL de chunks se reemplaza.
Los JSONL, NPZ, resúmenes y la base Chroma están excluidos de Git;
los cuatro gráficos de la comparación se incluyen en el repositorio.

La actualización de documentos tiene un flujo separado: reutiliza vectores sin
cambios en un NPZ nuevo y sincroniza Chroma. La ingesta completa genera todos los vectores.

## Comparación de las cuatro ingestas

Resultados de los resúmenes JSON del **30 y 31 de diciembre de 2026**: mismo
corpus de tres documentos, versión 1 y hashes coincidentes, lotes de 16 y
`fixed` en 120/30. Una corrida por configuración; los tiempos pueden variar.

| Modelo usado | Dimensiones | Ventana de entrada configurada |
| --- | ---: | ---: |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (local, CPU) | 384 | `sections`: 256; `fixed`: 128. Incluye tokens especiales. |
| `text-embedding-3-small` (OpenAI) | 1536 | 8192 tokens |

| Modelo / estrategia | Chunks | Truncados | Tiempo total | Costo API estimado (USD) |
| --- | ---: | ---: | ---: | ---: |
| Local / `sections` / 256 | 21 | 0 | 38,05 s | 0 |
| Local / `fixed` / 128 | 24 | 0 | 12,02 s | 0 |
| OpenAI / `sections` | 21 | 0 | 3,60 s | 0,00004832 |
| OpenAI / `fixed` | 24 | 0 | 2,46 s | 0,00005570 |

### Gráficos de embeddings

Los gráficos están en `data/figures/`. Se generaron desde los NPZ con
`ingest/visualizar_embeddings.py`, usando **PCA de dos componentes y SVD completa**,
ajustado por separado para cada colección. Cada punto es un chunk y el color
identifica el documento.

### Conclusiones

- **Sin truncamiento** en las cuatro configuraciones. El máximo local fue de
  148 tokens en `sections` y 123 en `fixed`.
- **Costo de API local: cero**. OpenAI procesó 2416 tokens con `sections` y 2785
  con `fixed`: este último costó un 15,3 % más. La estimación usa USD 0,02 por
  millón de tokens; ambas ingestas sumaron USD 0,00010402.

La estrategia y el modelo finales se elegirán comparando la calidad de recuperación
y respuesta con el mismo dataset y `top_k`.

## CLI: búsqueda y respuesta

El uso habitual consiste en enviar **solo la pregunta**. La CLI toma la
configuración de `[RAG]` en `config/config.toml`, busca en Chroma y genera
una respuesta JSON con citas, aplicando los controles de entrada y salida.

Desde la raíz, con el entorno virtual y las credenciales de chat y moderación
configuradas en `.env`:

```powershell
python -m src.rag "¿Cómo activo MFA?"
```

Desde la configuración se eligen la colección, el buscador, la cantidad de chunks,
el proveedor y modelo de chat, y el prompt YAML. Para búsqueda vectorial o híbrida,
los embeddings de la pregunta usan el modelo y la ventana guardados en la colección.

Si se elige búsqueda híbrida, se combinan BM25 y vectorial mediante **RRF**:
cada chunk suma `1 / (constante + posición)` por ranking, y se toman los `TOP_K`
con mayor suma. La primera posición es 1.

La salida incluye `respuesta`, `citas`, `abstencion` y `configuracion` con las
opciones utilizadas. Ejemplo ilustrativo de los campos de respuesta:

```json
{
  "respuesta": "Activá MFA con Google Authenticator o 1Password en tus cuentas corporativas. [id:it_manual#3]",
  "citas": ["it_manual#3"],
  "abstencion": false
}
```

Cuando no hay respaldo suficiente, la respuesta prevista es la frase de abstención
del YAML, con `abstencion: true` y sin citas.

### Configuración definitiva — pendiente de evals

Las evals permiten probar alternativas mediante parámetros, sin cambiar la
configuración de uso habitual. Al terminarlas, se completará esta tabla con los
valores elegidos y sus motivos, y se guardarán en `[RAG]` de `config/config.toml`
y en el YAML de generación. Desde entonces, la CLI los usará automáticamente
al recibir solo la pregunta. Los valores actuales son provisionales.

| Decisión | Valor elegido | Justificación y resultado de evals |
| --- | --- | --- |
| Colección: estrategia, embeddings y ventana (`COLECCION`) | Pendiente | Pendiente |
| Método de búsqueda (`BUSCADOR`) | Pendiente | Pendiente |
| Chunks de contexto (`TOP_K`) | Pendiente | Pendiente |
| Candidatos y constante RRF (`CANDIDATOS`, `RRF_CONSTANT`) | Pendiente | Pendiente |
| Proveedor y modelo de chat (`PROVIDER`, `MODEL`) | Pendiente | Pendiente |
| Prompt y parámetros de generación (`PROMPT_FILE` y YAML) | Pendiente | Pendiente |
