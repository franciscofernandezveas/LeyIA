"""integrations/whatsapp/reminders.py — Recordatorios automáticos de citas.

Envía el template recordatorio_agenda_manzzo ~24h antes de cada evento de
Google Calendar creado por el agente. Usa el mismo cliente async de
WhatsApp que el resto de la integración.

Persistencia:
  - public.reminders (PostgreSQL) es la fuente de verdad para evitar
    duplicados y mantener trazabilidad.
  - Google Calendar extendedProperties se mantiene como respaldo visual.

Config:
  REMINDER_TEMPLATE              default: recordatorio_agenda_manzzo
  REMINDER_TEMPLATE_LANG         default: es
  REMINDER_HOURS_BEFORE          default: 24
  REMINDER_CHECK_INTERVAL_SEC    default: 3600 (1h)
"""

import asyncio
import logging
import os
import re
from datetime import datetime, timedelta

from integrations.whatsapp.client import send_template
from integrations.whatsapp.db.repository import (
    record_reminder_failed,
    record_reminder_scheduled,
    record_reminder_sent,
)
from integrations.whatsapp.normalizer import _normalize_phone
from tools.google_calendar import CALENDAR_ID, TZ, _api_resource, _a_evento

logger = logging.getLogger("leyia-reminders")

REMINDER_TEMPLATE = os.getenv("REMINDER_TEMPLATE", "recordatorio_agenda_manzzo")
REMINDER_TEMPLATE_LANG = os.getenv("REMINDER_TEMPLATE_LANG", "es")
REMINDER_HOURS_BEFORE = int(os.getenv("REMINDER_HOURS_BEFORE", "24"))
REMINDER_CHECK_INTERVAL_SEC = int(os.getenv("REMINDER_CHECK_INTERVAL_SEC", "3600"))


def _extract_phone(event: dict) -> str | None:
    desc = event.get("description", "")
    m = re.search(r"Tel[eé]fono:\s*(\+?[\d\s-]+)", desc)
    return _normalize_phone(m.group(1)) if m else None


def _extract_name(event: dict) -> str:
    summary = event.get("summary", "")
    if "—" in summary:
        return summary.split("—")[-1].strip()
    desc = event.get("description", "")
    m = re.search(r"Lead captado por WhatsApp:\s*(.+?)\s*<", desc)
    if m:
        return m.group(1).strip()
    return "Cliente"


def _modalidad_from_event(event: dict) -> str:
    conference = event.get("conferenceData") or {}
    is_online = bool(
        conference.get("conferenceSolution")
        or conference.get("createRequest")
        or event.get("hangoutLink")
    )
    return "Online por Google Meet" if is_online else "Presencial en oficina"


def _primer_nombre(nombre: str) -> str:
    return (nombre or "Cliente").strip().split()[0][:60]


def _event_start_datetime(evento) -> datetime:
    """Combina fecha y hora del evento en un datetime con zona horaria."""
    try:
        dt = datetime.strptime(
            f"{evento.fecha} {evento.hora_inicio}", "%d/%m/%Y %H:%M"
        )
        return dt.replace(tzinfo=TZ)
    except Exception:
        return datetime.now(TZ)


def _ya_enviado_en_calendar(event: dict) -> bool:
    """Respaldo: marca en Google Calendar."""
    priv = event.get("extendedProperties", {}).get("private", {})
    return bool(priv.get("recordatorio_enviado"))


async def _marcar_calendar(event_id: str) -> None:
    """Respaldo: escribe la marca también en el evento de Calendar."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        None,
        lambda: _api_resource().events().patch(
            calendarId=CALENDAR_ID,
            eventId=event_id,
            body={
                "extendedProperties": {
                    "private": {
                        "recordatorio_enviado": datetime.now(TZ).isoformat()
                    }
                }
            },
        ).execute()
    )


async def _enviar_recordatorio_evento(event: dict) -> bool:
    event_id = event.get("id")
    if not event_id or event.get("status") == "cancelled":
        return False

    # Respaldo: si ya está marcado en Calendar, lo saltamos (aunque BD debería coincidir)
    if _ya_enviado_en_calendar(event):
        logger.debug("[reminders] evento %s ya marcado en Calendar", event_id)
        return True

    phone = _extract_phone(event)
    if not phone:
        logger.warning(
            "[reminders] evento %s sin teléfono en descripción; se omite",
            event_id,
        )
        return False

    try:
        evento = _a_evento(event)
    except Exception:
        logger.exception("[reminders] no se pudo parsear evento %s", event_id)
        return False

    # Claim en BD: public.reminders es la fuente de verdad anti-duplicados
    claimed = await record_reminder_scheduled(
        event_id=event_id,
        customer_phone=phone,
        event_summary=event.get("summary"),
        event_start=_event_start_datetime(evento),
        template_name=REMINDER_TEMPLATE,
        language_code=REMINDER_TEMPLATE_LANG,
    )
    if not claimed:
        logger.debug("[reminders] evento %s ya tiene recordatorio registrado", event_id)
        return False

    params = [
        _primer_nombre(_extract_name(event)),  # {{1}}
        evento.fecha,                           # {{2}}
        evento.hora_inicio,                     # {{3}}
        _modalidad_from_event(event),           # {{4}}
    ]

    provider_message_id = None
    try:
        result = await send_template(
            to=phone,
            template_name=REMINDER_TEMPLATE,
            language_code=REMINDER_TEMPLATE_LANG,
            body_params=params,
        )
        provider_message_id = (
            (result.get("messages") or [{}])[0].get("id") if result else None
        )
    except Exception as exc:
        logger.exception(
            "[reminders] falló envío a %s para evento %s", phone, event_id
        )
        await record_reminder_failed(event_id, str(exc))
        return False

    # Éxito: persistir en BD
    await record_reminder_sent(event_id, provider_message_id)

    # Respaldo: marcar en Calendar (best-effort, no bloquea si falla)
    try:
        await _marcar_calendar(event_id)
    except Exception:
        logger.exception(
            "[reminders] enviado pero no se pudo marcar evento %s en Calendar", event_id
        )

    logger.info(
        "[reminders] recordatorio enviado | evento=%s | tel=%s | msg_id=%s",
        event_id, phone, provider_message_id,
    )
    return True


async def _check_and_send():
    ahora = datetime.now(TZ)
    inicio = ahora + timedelta(hours=REMINDER_HOURS_BEFORE - 1)
    fin = ahora + timedelta(hours=REMINDER_HOURS_BEFORE)

    loop = asyncio.get_event_loop()
    try:
        events = await loop.run_in_executor(
            None,
            lambda: _api_resource().events().list(
                calendarId=CALENDAR_ID,
                timeMin=inicio.isoformat(),
                timeMax=fin.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            ).execute().get("items", [])
        )
    except Exception:
        logger.exception("[reminders] no se pudieron consultar eventos")
        return

    logger.info(
        "[reminders] %d eventos en ventana %s - %s",
        len(events), inicio.isoformat(), fin.isoformat(),
    )

    for event in events:
        await _enviar_recordatorio_evento(event)


async def reminder_loop():
    logger.info(
        "[reminders] iniciado | template=%s | horas_antes=%d | intervalo=%ss",
        REMINDER_TEMPLATE, REMINDER_HOURS_BEFORE, REMINDER_CHECK_INTERVAL_SEC,
    )
    while True:
        try:
            await _check_and_send()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[reminders] error en iteración")
        await asyncio.sleep(REMINDER_CHECK_INTERVAL_SEC)
