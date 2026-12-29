"""Rechazo correcto de preguntas fuera de base, sin llamadas a modelos."""


def resumir_rechazo(evaluaciones):
    """Cuenta abstenciones entre las generaciones válidas fuera de base.

    abstencion viene del generador: exige la frase exacta del prompt.
    Los errores de generación se separan y no participan del porcentaje.
    Los fallos de faithfulness o relevancia/correctitud no afectan el cálculo.
    Sin casos evaluables, el porcentaje queda en None.
    """
    fuera_de_base = [fila for fila in evaluaciones if fila["fuera_de_base"]]
    evaluables = [
        fila for fila in fuera_de_base
        if not fila.get("error_generacion") and type(fila.get("abstencion")) is bool
    ]
    correctos = sum(fila["abstencion"] for fila in evaluables)
    return {
        "rechazo": correctos / len(evaluables) if evaluables else None,
        "rechazos_correctos": correctos,
        "evaluables": len(evaluables),
        "errores": len(fuera_de_base) - len(evaluables),
    }
