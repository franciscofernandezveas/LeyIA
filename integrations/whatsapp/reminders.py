"""integrations/whatsapp/reminders.py — Recordatorios automáticos de citas.

Envía el template recordatorio_agenda_manzzo ~24h antes de cada evento de
Google Calendar creado por el agente. Usa el mismo cliente async de
WhatsApp que el resto de la integración.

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


def _ya_enviado(event: dict) -> bool:
    priv = event.get("extendedProperties", {}).get("private", {})
    return bool(priv.get("recordatorio_enviado"))


async def _marcar_enviado(event_id: str) -> None:
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(
        None,
        lambda: _api_resource().events().patch(
            calendarId=CALENDAR_ID,
            eventId=event_id,
            body={
                "extendedProperties": {
                    "private": {"recordatorio_enviado": datetime.now(TZ).isoformat()}
                }
            },
        ).execute()
    )


async def _enviar_recordatorio_evento(event: dict) -> bool:
    event_id = event.get("id")
    if not event_id or event.get("status") == "cancelled":
        return False
    if _ya_enviado(event):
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

    params = [
        _primer_nombre(_extract_name(event)),  # {{1}}
        evento.fecha,                            # {{2}}
        evento.hora_inicio,                      # {{3}}
        _modalidad_from_event(event),            # {{4}}
    ]

    try:
        await send_template(
            to=phone,
            template_name=REMINDER_TEMPLATE,
            language_code=REMINDER_TEMPLATE_LANG,
            body_params=params,
        )
    except Exception:
        logger.exception(
            "[reminders] falló envío a %s para evento %s", phone, event_id
        )
        return False

    try:
        await _marcar_enviado(event_id)
    except Exception:
        logger.exception(
            "[reminders] enviado pero no se pudo marcar evento %s", event_id
        )
        # Si no se marca, en la próxima iteración podría reenviarse.
        return True

    logger.info("[reminders] recordatorio enviado | evento=%s | tel=%s", event_id, phone)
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
