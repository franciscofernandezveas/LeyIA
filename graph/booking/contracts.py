"""graph/booking/contracts.py — Contratos del sub-agente de agendamiento.

Wizard de 3 pasos: captura_nombre → captura_email → captura_modalidad → propuesta.
El LLM PROPONE (BookingDecision), los validadores DISPONEN.

v1.1 — Fix F (paso 2): descriptions restrictivas en nombre/email del
       planner, para que el LLM no extraiga frases como "me interesa" o
       "deudora de pensión" como nombre del cliente.
"""
from typing import Literal

from pydantic import BaseModel, Field

from core.contracts import (
    BookingSignalLabel,
    BookingStageLabel,
    FranjaLabel,
    ModalidadLabel,
)

# Franjas coherentes con horario_contacto del intake (core/contracts.py)
FRANJA_HORAS: dict[FranjaLabel, tuple[int, int]] = {
    "manana": (9, 13),
    "tarde": (14, 18),
}

# Políticas del sub-flujo
AGENDA_TTL_HORAS = 24
AGENDA_DIAS_POR_TANDA = 1
AGENDA_HORAS_POR_DIA = 7
AGENDA_SLOTS_VENTANA_DIAS = 3
AGENDA_VENTANA_MAX_DIAS = 10
BOOKING_MAX_ATTEMPTS = 2

# False = crear directo; True = interrupt() HITL de aprobación operador
REQUIERE_APROBACION_AGENDAMIENTO = False


class BookingDecision(BaseModel):
    """Decisión del planner para ESTE turno."""
    accion: Literal[
        "iniciar_wizard",
        "entregar_nombre",
        "entregar_email",
        "entregar_modalidad",
        "entregar_datos",       # compatibilidad: aporte múltiple (no usado en wizard)
        "elegir_horario",
        "pedir_otra_fecha",
        "filtrar_franja",
        "consultar",
        "abortar",
    ]
    nombre: str | None = Field(
        default=None,
        description=(
            "Nombre de pila y apellido tal como lo declara el cliente. "
            "Jamás una frase que no sea un nombre propio (ej. 'me interesa', "
            "'deudora de pensión', 'quiero agendar'). Si el mensaje no "
            "contiene un nombre explícito, None."
        ),
    )
    email: str | None = Field(
        default=None,
        description=(
            "Correo en formato user@dominio.cl. Si viene dictado "
            "('juan arroba gmail punto com'), conviértelo. None si no hay."
        ),
    )
    modalidad: ModalidadLabel | None = None
    franja: FranjaLabel | None = None
    dias_offset: int | None = Field(
        default=None,
        description="0=hoy, 1=mañana, 7=la próxima semana",
    )
    eleccion: int | None = Field(
        default=None,
        description="Índice 1-based SOLO si se refiere inequívocamente a una opción vigente.",
    )
    confianza: float = 1.0
