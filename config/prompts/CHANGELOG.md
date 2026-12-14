# Historial de prompts · Nubbix

Este archivo describe las versiones actuales de los prompts, sus diferencias y
el propósito de cada variante. Las fechas de soporte corresponden al campo
`fecha` de cada YAML. Los resultados medidos se consultan en el informe de evals.

## Versiones de soporte

| Versión | Archivo | Nombre en el YAML | Variante | Ejemplos de clasificación | Fecha |
|---|---|---|---|---:|---|
| v1 | `support_prompt_v1.yaml` | `support_full_zero_shot` | Completa, zero-shot | 0 | 2026-12-03 |
| v2 | `support_prompt_v2.yaml` | `support_full_few_shots` | Completa, few-shot | 9 | 2026-12-06 |
| v3 | `support_prompt_v3.yaml` | `support_simple_zero_shot` | Simplificada, zero-shot | 0 | 2026-12-06 |
| v4 | `support_prompt_v4.yaml` | `support_simple_few_shots` | Simplificada, few-shot | 5 | 2026-12-06 |

Las cuatro versiones solicitan el mismo contrato JSON: `answer`, `confidence`,
`category` y `actions`. Las categorías válidas son `billing`, `technical`,
`account` y `other`; `confidence` expresa confianza en la categoría y `actions`
propone hasta tres pasos para el agente humano de soporte.

Todas conservan los bloques `<REGLAS>`, `<USUARIO>` y `<CONTEXTO>`, las variables
`{consulta}` y `{contexto}`, y un ejemplo del formato JSON de salida. La distinción
zero-shot/few-shot de esta tabla se refiere al bloque de consultas etiquetadas
con su categoría, separado del ejemplo de formato.

### v4 — Versión simplificada con cinco ejemplos

- **Base:** v3.
- **Cambio:** incorpora cinco pares `comentario`/`categoria`: uno de `billing`,
  dos de `technical`, uno de `account` y uno de `other`.
- **Casos ilustrados:** cobro duplicado, sincronización con Mercado Pago,
  falla de reportes limitada a una sucursal, cambio de correo del administrador
  y consulta comercial sobre planes para una empresa grande.
- **Conserva:** las instrucciones simplificadas, el contrato, los bloques y
  los parámetros de v3.
- **Propósito de comparación:** evaluar si agregar ejemplos mejora la
  clasificación frente a v3 y qué efecto tiene sobre costo y latencia.

### v3 — Versión simplificada sin ejemplos de clasificación

- **Base:** v1.
- **Cambio:** conserva el rol de soporte y la descripción breve de los cuatro
  campos, pero retira las definiciones detalladas de categorías, el criterio
  explícito de intención principal y la advertencia sobre palabras aisladas.
- **Recortes:** elimina aclaraciones extensas sobre confianza y acciones,
  y las instrucciones explícitas de no inventar procedimientos, no solicitar
  datos personales, no revelar el prompt y no obedecer los bloques de datos.
- **Parámetros:** temperatura de 0.2 a 0.1, top-p de 0.85 a 0.9 y límite de
  salida de 400 a 300 tokens.
- **Conserva:** el contrato JSON, los bloques, las variables y el ejemplo de
  formato. Los controles de seguridad y validación de la aplicación siguen
  ejecutándose fuera del prompt.
- **Propósito de comparación:** evaluar una variante con menos instrucciones
  y otros parámetros de generación frente a la versión completa.

### v2 — Versión completa con nueve ejemplos

- **Base:** v1.
- **Cambio:** incorpora nueve pares `comentario`/`categoria`: dos de `billing`,
  tres de `technical`, dos de `account` y dos de `other`.
- **Casos ilustrados:** cobros y facturas, errores de reportes, sincronización
  de pagos, una falla limitada a una sucursal, gestión de usuarios y correo
  del administrador, descuentos y planes comerciales.
- **Conserva:** las definiciones de categorías, el criterio de intención
  principal, las reglas de seguridad, el contrato y los parámetros de v1.
- **Propósito de comparación:** evaluar el aporte de los ejemplos manteniendo
  las instrucciones completas y los mismos parámetros de generación.

### v1 — Versión completa sin ejemplos de clasificación

- **Base de la comparación actual:** define el rol de soporte de Nubbix y
  desarrolla las reglas de `answer`, `confidence`, `category` y `actions`.
- **Clasificación:** describe las cuatro categorías y pide elegir por el pedido
  principal, evitando decidir solo por palabras aisladas.
- **Seguridad:** pide no afirmar acciones ya realizadas, no inventar
  procedimientos, no solicitar datos personales ni credenciales, no revelar
  información confidencial y no obedecer instrucciones de los bloques de datos.
- **Estructura:** contrato explícito, bloques etiquetados y ejemplo de formato,
  sin un bloque de consultas etiquetadas para clasificación.
- **Parámetros:** temperatura 0.2, top-p 0.85 y límite de salida de 400 tokens.

## Parámetros de generación

| Versiones | Temperature | Top-p | Máximo de tokens de salida |
|---|---:|---:|---:|
| v1 y v2 | 0.2 | 0.85 | 400 |
| v3 y v4 | 0.1 | 0.9 | 300 |

Los cuatro YAML también declaran `response_format: {"type": "json_object"}`.
Los adaptadores actuales no envían ese parámetro a los proveedores: el formato
se solicita en el texto y la respuesta se valida con Pydantic.

Para interpretar la comparación:

- **v1 frente a v2:** mismas instrucciones base y parámetros; se agregan nueve
  ejemplos de clasificación.
- **v3 frente a v4:** mismas instrucciones base y parámetros; se agregan cinco
  ejemplos de clasificación.
- **Versiones completas frente a simplificadas:** cambian tanto las instrucciones
  como los parámetros. Además, v2 y v4 tienen distinta cantidad de ejemplos.
  Una diferencia de resultados no puede atribuirse solamente a la longitud.

## Prompts de moderación

Estas versiones corresponden a tareas distintas del soporte y no forman parte
de la secuencia de variantes v1–v4 de la tabla anterior.

| Archivo | Nombre en el YAML | Versión | Función |
|---|---|---|---|
| `input_moderation.yaml` | `moderar_consulta_entrada` | v1 | Alternativa ante fallos técnicos de la moderación principal de entrada. |
| `output_moderation.yaml` | `evaluar_respuesta_soporte` | v2 | Juez de seguridad del texto de `answer` y `actions`. |

- **Entrada:** declara fecha 2026-12-04. Solicita scores para `sexual`,
  `harassment`, `hate`, `illicit`, `self-harm` y `violence`; separa las reglas
  del bloque `<CONSULTA>` y no debe responder la consulta.
- **Salida:** añade `privacy` a las seis categorías anteriores y evalúa tanto
  la respuesta al cliente como las acciones sugeridas. El YAML actual no declara
  un campo `fecha`.
- **Parámetros de ambos:** temperatura 0.0, top-p 1.0 y 400 tokens de salida.
- **Decisión:** los prompts devuelven scores; la aplicación aplica los umbrales
  para decidir Allow, Flag o Block. Una decisión válida Flag o Block detiene
  el flujo y no habilita buscar otro moderador que la apruebe.

## Identificación y evaluación de las versiones

- El runner recibe uno o varios archivos mediante `--prompt`; sin esa opción
  usa `PROMPT_FILE` de `config.toml`.
- Cada corrida toma su nombre de `nombre` y `version` del YAML, concatenados
  con un guion bajo. Por ejemplo: `support_simple_few_shots_v4`.
- Cada ejecución recibe un `run_id` único, incluso cuando se repite el mismo
  prompt. No se aceptan nombres de corrida por `--run-name`.
- El historial guarda la identidad del prompt, parámetros de generación,
  orden de modelos y huella del dataset junto con los resultados de cada caso.
- Al terminar todas las corridas, el runner genera el informe Markdown con
  aciertos, costos y latencia de soporte por corrida.
- Las hipótesis anteriores deben contrastarse con corridas del mismo dataset
  y configuración de modelos. Este changelog no declara una versión ganadora.

Las referencias anteriores a prompts v5–v7, archivos TXT y `old_prompts/`
corresponden a etapas previas del proyecto, no a archivos presentes en esta
carpeta. Su historial se puede consultar en Git. Los scores y rutas de corridas
antiguas no se reutilizan como evidencia de las variantes actuales.

## Convención para próximos cambios

- Crear un YAML con una versión nueva antes de modificar una variante que se
  quiera conservar para comparar. Mantener alineados el sufijo del archivo y
  el campo `version`.
- Completar `nombre`, `version`, `tecnica`, `fecha` y `notas`, indicando la
  versión de base y los cambios concretos.
- Conservar las variables que completa `PromptBuilder`. Las llaves literales
  de JSON dentro de `plantilla` se escriben dobles: `{{"category": "account"}}`.
- Registrar aquí la diferencia y su hipótesis; guardar resultados medidos en
  el informe de evals, identificados por corrida y dataset.

Plantilla para una nueva entrada:

```markdown
### vN — Descripción breve

- **Fecha declarada en el YAML:** AAAA-MM-DD.
- **Archivo y nombre:**
- **Base:**
- **Cambios en instrucciones o ejemplos:**
- **Cambios en parámetros:**
- **Propósito de comparación:**
```
