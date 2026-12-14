import re
from pathlib import Path


PATTERNS_PATH = Path(__file__).resolve().parents[2] / "config" / "security_patterns.txt"


def sanitize_user(text: str) -> bool:
    """Devuelve False ante patrones de control, jailbreak o datos personales."""
    try:
        lines = PATTERNS_PATH.read_text(encoding="utf-8-sig").splitlines()
        patterns = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
        if not patterns:
            raise ValueError("El archivo de patrones de seguridad no puede estar vacío.")
        controls = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    except (OSError, re.error) as error:
        raise ValueError(f"No se pudieron cargar los patrones de seguridad: {error}") from error
    return not any(control.search(text) for control in controls)
