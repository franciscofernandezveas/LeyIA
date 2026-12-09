"""integrations/whatsapp/reminders.py — Recordatorios automáticos de citas.

Envía el template recordatorio_agenda_manzzo ~24h antes de cada evento de
Google Calendar creado por el agente.

Fuente de datos:
  - public.bookings: datos del cliente (teléfono, nombre, modalidad, hora).
  - Google Calendar: respaldo si no hay booking.

Persistencia:
  - public.reminders (PostgreSQL) es la fuente de verdad anti-duplicados.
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
from datetime import datetime, timedelta, timezone

from integrations.whatsapp.client import send_template
from integrations.whatsapp.db.repository import (
    get_booking_by_event_id,
    mark_booking_notified,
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


def _base_event_id(event_id: str) -> str:
    """Para eventos recurrentes Calendar agrega sufijo _YYYYMMDDTHHMMSSZ."""
    return event_id.split("_")[0] if "_" in event_id else event_id


def _extract_phone(event: dict) -> str | None:
    desc = event.get("description", "")
    m = re.search(r"Tel[eé]fono:\s*(\+?[\d\s-]+)", desc)
    return _normalize_phone(m.group(1)) if m else None


def _phone_from_thread_id(thread_id: str | None) -> str | None:
    if not thread_id:
        return None
    # Acepta 'wa-56912345678', '56912345678', 'Wa-56 9 1234 5678', etc.
    cleaned = re.sub(r"^wa-", "", thread_id, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"[\s\-\(\)]", "", cleaned)
    return _normalize_phone(cleaned)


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


def _modalidad_from_booking(modalidad: str | None, meet_link: str | None) -> str:
    if not modalidad:
        return "Presencial en oficina"
    lowered = modalidad.lower()
    if "online" in lowered or "meet" in lowered or bool(meet_link):
        return "Online por Google Meet"
    return "Presencial en oficina"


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


async def _resolve_event_data(event: dict) -> dict | None:
    """
    Consolida datos del recordatorio.
    Fuente primaria: public.bookings.
    Fallback: descripción del evento de Google Calendar.
    """
    event_id = event.get("id")
    if not event_id:
        return None

    booking = await get_booking_by_event_id(event_id)
    if booking:
        # No enviar recordatorios de citas canceladas o no confirmadas
        if booking.get("status") != "confirmed" or booking.get("cancelled_at"):
            logger.info(
                "[reminders] booking %s cancelada/no confirmada; se omite evento %s",
                booking["id"], event_id,
            )
            return None

        phone = _phone_from_thread_id(booking.get("thread_id"))

        inicio_cita = booking.get("inicio_cita")
        start_dt = None
        if inicio_cita:
            if inicio_cita.tzinfo:
                start_dt = inicio_cita.astimezone(TZ)
            else:
                start_dt = inicio_cita.replace(tzinfo=timezone.utc).astimezone(TZ)

        return {
            "source": "booking",
            "booking_id": booking.get("id"),
            "phone": phone,
            "name": booking.get("cliente_nombre") or _extract_name(event),
            "modalidad": _modalidad_from_booking(
                booking.get("modalidad"), booking.get("meet_link")
            ),
            "fecha": booking.get("fecha"),
            "hora_inicio": booking.get("hora_inicio"),
            "start_dt": start_dt,
        }

    # Fallback: extraer teléfono de la descripción de Calendar
    phone = _extract_phone(event)
    if not phone:
        return None

    try:
        evento = _a_evento(event)
    except Exception:
        logger.exception("[reminders] no se pudo parsear evento %s", event_id)
        return None

    return {
        "source": "calendar",
        "booking_id": None,
        "phone": phone,
        "name": _extract_name(event),
        "modalidad": _modalidad_from_event(event),
        "fecha": evento.fecha,
        "hora_inicio": evento.hora_inicio,
        "start_dt": _event_start_datetime(evento),
    }


def _ya_enviado_en_calendar(event: dict) -> bool:
    priv = event.get("extendedProperties", {}).get("private", {})
    return bool(priv.get("recordatorio_enviado"))


async def _marcar_calendar(event_id: str) -> None:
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

    if _ya_enviado_en_calendar(event):
        logger.debug("[reminders] evento %s ya marcado en Calendar", event_id)
        return True

    data = await _resolve_event_data(event)

    # Evento sin booking ni teléfono en descripción: INFO en vez de WARNING
    if data is None:
        logger.info(
            "[reminders] evento %s sin booking ni teléfono en descripción; se omite",
            event_id,
        )
        return False

    if not data["phone"]:
        logger.warning(
            "[reminders] evento %s con booking/thread_id inválido y sin teléfono en descripción; se omite",
            event_id,
        )
        return False

    phone = data["phone"]
    start_dt = data["start_dt"]

    # Claim anti-duplicados en public.reminders
    claimed = await record_reminder_scheduled(
        event_id=event_id,
        customer_phone=phone,
        event_summary=event.get("summary"),
        event_start=start_dt,
        template_name=REMINDER_TEMPLATE,
        language_code=REMINDER_TEMPLATE_LANG,
    )
    if not claimed:
        logger.debug("[reminders] evento %s ya tiene recordatorio registrado", event_id)
        return False

    params = [
        _primer_nombre(data["name"]),  # {{1}}
        data["fecha"],                  # {{2}}
        data["hora_inicio"],            # {{3}}
        data["modalidad"],              # {{4}}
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

    # Reflejar el envío en bookings (best-effort)
    if data.get("booking_id"):
        try:
            await mark_booking_notified(data["booking_id"])
        except Exception:
            logger.exception(
                "[reminders] enviado pero no se pudo marcar booking %s", data["booking_id"]
            )

    # Respaldo: marcar en Calendar (best-effort)
    try:
        await _marcar_calendar(event_id)
    except Exception:
        logger.exception(
            "[reminders] enviado pero no se pudo marcar evento %s en Calendar", event_id
        )

    logger.info(
        "[reminders] recordatorio enviado | evento=%s | fuente=%s | tel=%s | msg_id=%s",
        event_id, data["source"], phone, provider_message_id,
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
