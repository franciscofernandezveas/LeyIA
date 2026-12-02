"""Política determinista de seguimiento."""

import os
import unicodedata
from datetime import datetime, timedelta, timezone


FOLLOWUP_ENABLED = True
# None habilita el seguimiento para cualquier número de cliente.
FOLLOWUP_ALLOWED_PHONES = None

GENERIC_DELAY_MIN = 240
GENERIC_CHAIN_DELAY_MIN = 960
GENERIC_MAX_ATTEMPTS = 2
EXCLUDE_URGENCY_ALTA = True
REQUIRE_KNOWN_RISK = True

GENERIC_BODY_1 = (
    "Hola 👋 Quedamos atentos por si deseas continuar con tu consulta. "
    "Responde este mensaje y retomamos de inmediato. "
    "Si prefieres no recibir recordatorios, escribe SALIR."
)
GENERIC_BODY_2 = (
    "¿Aún te interesa retomar tu consulta? Estamos disponibles para ayudarte. "
    "Si ya no lo necesitas, ignora este mensaje o escribe SALIR."
)


def enabled() -> bool:
    return FOLLOWUP_ENABLED


def contact_enabled(phone: str) -> bool:
    return FOLLOWUP_ALLOWED_PHONES is None or phone in FOLLOWUP_ALLOWED_PHONES


def meta_time(raw):
    try:
        dt = datetime.fromtimestamp(int(raw), timezone.utc)
        return dt if dt <= datetime.now(timezone.utc) else None
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def booking_deadline(state):
    try:
        started = datetime.fromisoformat(
            state["agenda_started_en"].replace("Z", "+00:00")
        )
        if started.tzinfo is None:
            return None
        return started + timedelta(
            hours=int(os.getenv("AGENDA_CAPTURA_TTL_HORAS", "2"))
        )
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return None


def _normalize(text):
    normalized = unicodedata.normalize("NFD", (text or "").casefold())
    without_accents = "".join(
        char for char in normalized if unicodedata.category(char) != "Mn"
    )
    return " ".join(without_accents.strip(" .!?¡¿").split())


def is_farewell(text):
    """Detecta un cierre amable del usuario."""
    return _normalize(text) in {
        "gracias",
        "muchas gracias",
        "ok gracias",
        "ya esta gracias",
        "eso era todo",
        "nada mas gracias",
        "eso es todo gracias",
        "chao",
        "adios",
        "nos vemos",
        "perfecto gracias",
        "vale gracias",
    }


def is_optout(text):
    return _normalize(text) in {
        "salir",
        "no mas recordatorios",
        "no me contacten",
        "stop",
        "no me escriban mas",
        "no quiero recibir mas mensajes",
        "no quiero mas recordatorios",
    }


def exclusion_reason(state, *, last_user_text=None):
    answers = state.get("intake_respuestas") or {}
    risk = state.get("followup_risk")
    urgency = state.get("urgency")

    risk_blocked = risk is True or (REQUIRE_KNOWN_RISK and risk is not False)
    urgency_blocked = urgency not in ("alta", "media", "baja") or (
        EXCLUDE_URGENCY_ALTA and urgency == "alta"
    )

    checks = (
        (not state.get("session_id"), "missing_session"),
        (state.get("closed"), "closed"),
        (risk_blocked, "risk_true_or_unknown"),
        (urgency_blocked, "urgency_high_or_unknown"),
        (state.get("intake_completado"), "intake_completed"),
        (
            state.get("intake_exit") in ("end", "pausa", "handoff", "cta_cierre"),
            "intake_exit",
        ),
        (answers.get("consentimiento_datos") is False, "consent_denied"),
        (answers.get("detenido") is True, "detention"),
        (state.get("booking"), "existing_booking_state"),
        (is_farewell(last_user_text), "farewell"),
    )
    return next((reason for blocked, reason in checks if blocked), None)


def plan(state, *, last_user_text=None):
    if exclusion_reason(state, last_user_text=last_user_text):
        return None

    stage = state.get("booking_stage")
    if stage in ("captura_nombre", "captura_email", "captura_modalidad", "propuesta"):
        if state.get("route") != "agendar_asesoria":
            return None
        return (
            "booking:" + stage,
            30,
            "¿Te gustaría continuar con tu reserva? Si deseas retomarla, "
            "responde a la pregunta anterior. Si prefieres no recibir "
            "recordatorios, escribe SALIR.",
        )

    if state.get("handoff_choice_pending") and state.get("route") == "handoff_choice":
        return (
            "handoff",
            60,
            "¿Te gustaría continuar con la atención? Puedes responder a la "
            "pregunta anterior. Si prefieres no recibir recordatorios, escribe SALIR.",
        )

    if (
        state.get("route") == "intake_lead"
        and state.get("intake_activo")
        and state.get("intake_stage") == "preguntando"
        and (state.get("intake_respuestas") or {}).get("consentimiento_datos") is True
    ):
        return (
            "intake:" + str(state.get("intake_idx")),
            60,
            "Si deseas continuar con tu atención, puedes responder a la pregunta "
            "anterior. Si prefieres no recibir recordatorios, escribe SALIR.",
        )

    return ("generic", GENERIC_DELAY_MIN, GENERIC_BODY_1)


def schedule_times(inbound, now, delay):
    expires = inbound + timedelta(hours=22)
    due = now + timedelta(minutes=delay)
    return (due, expires) if due < expires else None