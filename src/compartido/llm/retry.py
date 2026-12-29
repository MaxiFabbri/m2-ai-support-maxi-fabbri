import math
import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from google.genai.errors import APIError as GeminiAPIError
from openai import APIConnectionError, APIStatusError

from src.compartido.config import validate_retry_delays
from src.compartido.errors import RespuestaVaciaError


# Los SDK pueden usar httpx o httpx2 según la versión instalada.
TRANSPORT_ERRORS = ()
TIMEOUT_ERRORS = ()
try:
    from httpx import TransportError, TimeoutException
    TRANSPORT_ERRORS += (TransportError,)
    TIMEOUT_ERRORS += (TimeoutException,)
except ImportError:
    pass
try:
    from httpx2 import TransportError, TimeoutException
    TRANSPORT_ERRORS += (TransportError,)
    TIMEOUT_ERRORS += (TimeoutException,)
except ImportError:
    pass


def _retry_after_seconds(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    values = (getattr(error, "retry_after", None), headers.get("retry-after"), headers.get("Retry-After"))
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            continue
        try:
            seconds = float(value)
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                seconds = max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                continue
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    return None


def jitter(attempt: int, base_seconds: float = 1, max_seconds: float = 8, *, error: Exception | None = None) -> float:
    """Respeta Retry-After; si no existe, usa backoff exponencial más jitter."""
    validate_retry_delays(base_seconds, max_seconds)
    if type(attempt) is not int or attempt < 1:
        raise ValueError("El intento debe ser un entero mayor que cero.")
    if error is not None:
        retry_after = _retry_after_seconds(error)
        if retry_after is not None:
            return retry_after
    ceiling = min(max_seconds, base_seconds)
    for _ in range(attempt - 1):
        ceiling = min(max_seconds, ceiling * 2)
        if ceiling == max_seconds or ceiling == 0:
            break
    return min(max_seconds, ceiling + random.uniform(0, 1))


def is_transient_error(error: Exception) -> bool:
    if isinstance(error, (APIConnectionError, TimeoutError, ConnectionError, RespuestaVaciaError) + TRANSPORT_ERRORS):
        return True
    if isinstance(error, APIStatusError):
        status = error.status_code
    elif isinstance(error, GeminiAPIError):
        status = error.code
    else:
        return False
    return status in (408, 409, 429) or (isinstance(status, int) and 500 <= status < 600)
