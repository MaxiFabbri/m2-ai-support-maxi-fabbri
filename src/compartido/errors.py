class ErrorAplicacion(Exception):
    """Clase base de los errores propios de la aplicación."""

    status_code = 500


class ConsultaInvalidaError(ErrorAplicacion):
    """La consulta no se puede procesar. No se reintenta."""

    status_code = 400


class ContratoInvalidoError(ErrorAplicacion):
    """Se agotaron los intentos sin obtener una respuesta que cumpla el contrato."""

    status_code = 502


class RespuestaVaciaError(ErrorAplicacion):
    """El proveedor respondió sin texto; se puede volver a consultar."""

    status_code = 502


class SolicitudFallidaError(ErrorAplicacion):
    """Se agotaron los intentos ante fallos temporales del proveedor."""

    status_code = 502


class CredencialesInvalidasError(ErrorAplicacion):
    """El proveedor rechazó las credenciales configuradas."""

    status_code = 401


class PermisoDenegadoError(ErrorAplicacion):
    """Las credenciales no permiten acceder al recurso solicitado."""

    status_code = 403


class LimiteSolicitudesError(ErrorAplicacion):
    """El proveedor rechazó la solicitud por un límite de uso."""

    status_code = 429


class ErrorConfiguracion(ErrorAplicacion):
    """Falta una opción requerida o su valor es inválido."""

    status_code = 500


class ProveedorNoDisponibleError(ErrorAplicacion):
    """El servicio del proveedor no está disponible."""

    status_code = 503


class TiempoEsperaAgotadoError(ErrorAplicacion):
    """El proveedor no respondió dentro del tiempo permitido."""

    status_code = 504


class MuestraInvalidaError(ErrorAplicacion):
    """Interrumpe la evaluación cuando falla uno de los jueces requeridos."""

    def __init__(self, muestra, juez, motivo):
        self.muestra = {**muestra, "estado": "invalida", "juez": juez, "motivo": motivo}
        super().__init__(
            f"Muestra INVÁLIDA: {muestra['id']} | {muestra['buscador']} | k={muestra['k']}\n"
            f"Juez: {juez}\nMotivo: {motivo}"
        )
