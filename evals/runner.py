"""Ejecuta el evaluador existente para una colección, sin duplicar su lógica.

Desde la raíz del proyecto:
python -m evals.runner --collection nubbix_openai_sections
python -m evals.runner --collection nubbix_openai_fixed_120_30
"""

from src.evaluacion.evaluar_golden import main


if __name__ == "__main__":
    main()
