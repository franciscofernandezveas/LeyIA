"""Política determinista; sin efectos externos."""
import os
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo


def enabled():
    return os.getenv("FOLLOWUP_ENABLED", "false").lower() == "true"


def meta_time(raw):
    try:
        dt = datetime.fromtimestamp(int(raw), timezone.utc)
        return dt if dt <= datetime.now(timezone.utc) else None
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def booking_deadline(state):
    try:
        started = datetime.fromisoformat(state['agenda_started_en'].replace('Z', '+00:00'))
        if started.tzinfo is None:
            return None
        return started + timedelta(hours=int(os.getenv('AGENDA_CAPTURA_TTL_HORAS', '2')))
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return None


def plan(state):
    if (not state.get("session_id") or state.get("closed")
        or state.get("followup_risk") is not False
        or state.get("urgency") not in ("media", "baja")
        or state.get("intake_completado")
        or state.get("intake_exit") in ("end", "pausa", "handoff", "cta_cierre")
        or (state.get("intake_respuestas") or {}).get("consentimiento_datos") is False
        or (state.get("intake_respuestas") or {}).get("detenido") is True):
        return None
    stage = state.get("booking_stage")
    if state.get("booking"):
        return None
    if stage in ("captura_nombre", "captura_email", "captura_modalidad", "propuesta"):
        if state.get("route") != "agendar_asesoria":
            return None
        return ("booking:" + stage, 30, "¿Te gustaría continuar con tu reserva? Si deseas retomarla, responde a la pregunta anterior. Si prefieres no recibir recordatorios, escribe SALIR.")
    if state.get("handoff_choice_pending") and state.get("route") == "handoff_choice":
        return ("handoff", 60, "¿Te gustaría continuar con la atención? Puedes responder a la pregunta anterior. Si prefieres no recibir recordatorios, escribe SALIR.")
    if state.get("route") == "intake_lead" and state.get("intake_activo") and state.get("intake_stage") == "preguntando" and (state.get("intake_respuestas") or {}).get("consentimiento_datos") is True:
        return ("intake:" + str(state.get("intake_idx")), 60, "Si deseas continuar con tu atención, puedes responder a la pregunta anterior. Si prefieres no recibir recordatorios, escribe SALIR.")
    return None


def schedule_times(inbound, now, delay):
    expires = inbound + timedelta(hours=22)
    due = now + timedelta(minutes=delay)
    local = due.astimezone(ZoneInfo("America/Santiago"))
    if local.hour < 9:
        due = local.replace(hour=9, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    elif local.hour >= 20:
        due = (local + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    return (due, expires) if due < expires else None


def is_optout(text):
    import unicodedata
    normalized = ''.join(c for c in unicodedata.normalize('NFD', (text or '').casefold()) if unicodedata.category(c) != 'Mn')
    normalized = ' '.join(normalized.strip(' .!?¡¿').split())
    return normalized in {'salir', 'no mas recordatorios', 'no me contacten', 'stop', 'no me escriban mas', 'no quiero recibir mas mensajes', 'no quiero mas recordatorios'}
