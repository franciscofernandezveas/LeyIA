"""integrations/whatsapp/db/repository.py — Persistencia de mensajes WA.

Convención de thread_id: 'wa-<teléfono>' (guión medio).
Sesiones: cada 24h de inactividad se cierra la conversación activa y se
crea una nueva al recibir el siguiente mensaje. Se controla con la env var
CONVERSATION_TTL_HORAS (default 24).
"""
import json
import logging
import os

from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert

from .connection import async_session
from .models import MessageRecord
from ..normalizer import WhatsAppMessage
from ..followup import meta_time, is_optout
from core.threads import wa_thread_id, normalize_thread_id

logger = logging.getLogger(__name__)

# TTL de sesión: si pasan estas horas sin actividad, la próxima interacción
# abre una conversación NUEVA (la anterior queda cerrada con closed_at).
SESSION_TTL_HORAS = int(os.getenv("CONVERSATION_TTL_HORAS", "24"))


async def ensure_conversation(thread_id: str, phone: str) -> dict:
    """Garantiza una sesión abierta e informa si esta llamada la creó."""
    async with async_session.begin() as session:
        return await _ensure_conversation(session, thread_id, phone)


async def _ensure_conversation(session, thread_id: str, phone: str) -> dict:
    thread_id = normalize_thread_id(thread_id)
    params = {"tid": thread_id, "ttl": SESSION_TTL_HORAS, "phone": phone or ""}

    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:tid, 0))"),
        params,
    )
    previous = (await session.execute(text("""
        SELECT id::text
        FROM conversations
        WHERE thread_id = :tid AND closed_at IS NULL
    """), params)).scalar_one_or_none()

    await session.execute(text("""
        UPDATE conversations
        SET closed_at = updated_at, status = 'closed'
        WHERE thread_id = :tid
          AND closed_at IS NULL
          AND updated_at < now() - make_interval(hours => :ttl)
    """), params)

    created = (await session.execute(text("""
        INSERT INTO conversations
            (thread_id, channel, status, metadata, created_at, updated_at)
        SELECT CAST(:tid AS text), 'wa', 'open',
               jsonb_build_object('origen', 'wa_webhook',
                                  'telefono', CAST(:phone AS text)),
               now(), now()
        WHERE NOT EXISTS (
            SELECT 1 FROM conversations
            WHERE thread_id = :tid AND closed_at IS NULL
        )
        RETURNING id::text
    """), params)).scalar_one_or_none()

    active = (await session.execute(text("""
        UPDATE conversations
        SET updated_at = now(),
            channel = CASE
                WHEN channel IS NULL OR channel IN ('desconocido', 'sin_canal')
                THEN 'wa'
                ELSE channel
            END
        WHERE thread_id = :tid AND closed_at IS NULL
        RETURNING id::text
    """), params)).scalar_one()

    return {
        "conversation_id": active,
        "previous_conversation_id": previous,
        "opened_new_session": created is not None,
    }


async def _attribute_followup(session, tid, received, wamid, conversation):
    result = await session.execute(text("""
        WITH target AS (
            SELECT f.id
            FROM whatsapp_followups f
            WHERE f.thread_id = :tid
              AND f.sent_at IS NOT NULL
              AND f.responded_at IS NULL
              AND f.sent_at < :received
              AND :received <= f.sent_at + interval '24 hours'
            ORDER BY f.sent_at DESC, f.id DESC
            LIMIT 1
            FOR UPDATE
        )
        UPDATE whatsapp_followups f
        SET responded_at = now()
        FROM target
        WHERE f.id = target.id AND f.responded_at IS NULL
        RETURNING f.id, f.session_id, f.attempt, f.kind, f.sent_at, f.responded_at
    """), {"tid": tid, "received": received})
    followup = result.mappings().one_or_none()
    if followup is None:
        return

    session_id = str(followup["session_id"])
    followup_id = str(followup["id"])
    audit_params = {
        "tid": tid,
        "sid": session_id,
        "followup_id": followup_id,
        "sent_at": followup["sent_at"],
    }

    # chain_next() puede haber incrementado el intento de la fila reutilizable.
    sent_attempt = (await session.execute(text("""
        SELECT (event->>'attempt')::integer
        FROM conversations c
        CROSS JOIN LATERAL jsonb_array_elements(
            COALESCE(c.metadata->'followup_events', '[]'::jsonb)
        ) AS events(event)
        WHERE c.id::text = :sid AND c.thread_id = :tid
          AND event->>'type' = 'followup_sent'
          AND event->>'followup_id' = :followup_id
          AND CAST(event->>'sent_at' AS timestamptz) = :sent_at
        LIMIT 1
    """), audit_params)).scalar_one_or_none()

    reactivated = conversation["opened_new_session"]
    events = [{
        "type": "followup_responded",
        "followup_id": followup_id,
        "attempt": sent_attempt if sent_attempt is not None else followup["attempt"],
        "response_wamid": wamid,
        "responded_at": followup["responded_at"].isoformat(),
        "session_id": session_id,
        "reason": "inbound_after_followup",
        "outcome": "reactivated" if reactivated else "responded",
    }]
    if reactivated:
        events.append({
            "type": "conversation_reactivated",
            "followup_id": followup_id,
            "response_wamid": wamid,
            "previous_conversation_id": session_id,
            "conversation_id": conversation["conversation_id"],
        })

    audit = await session.execute(text("""
        UPDATE conversations
        SET metadata = jsonb_set(
            COALESCE(metadata, '{}'::jsonb),
            '{followup_events}',
            COALESCE(metadata->'followup_events', '[]'::jsonb)
                || CAST(:events AS jsonb),
            true
        )
        WHERE id::text = :sid AND thread_id = :tid
        RETURNING id
    """), {"tid": tid, "sid": session_id, "events": json.dumps(events)})
    audit.scalar_one()

    if not reactivated:
        return

    target_conversation_id = str(conversation["conversation_id"])

    if target_conversation_id == session_id:
        raise RuntimeError(
            "Reactivación inconsistente: la conversación destino "
            "coincide con la conversación origen"
        )

    alert = await session.execute(text("""
        UPDATE conversations
        SET
            followup_reactivation_alert_at = :reactivated_at,
            followup_reactivation_ack_at = NULL,
            followup_reactivation_followup_id =
                CAST(:followup_id AS uuid),
            followup_reactivation_source_conversation_id =
                CAST(:source_conversation_id AS uuid)
        WHERE id = CAST(:target_conversation_id AS uuid)
          AND thread_id = :tid
          AND closed_at IS NULL
        RETURNING id::text
    """), {
        "reactivated_at": followup["responded_at"],
        "followup_id": followup_id,
        "source_conversation_id": session_id,
        "target_conversation_id": target_conversation_id,
        "tid": tid,
    })

    if alert.scalar_one_or_none() is None:
        raise RuntimeError(
            "No se pudo proyectar la alerta de reactivación del "
            f"follow-up {followup_id} en la conversación "
            f"{target_conversation_id}"
        )


async def register_message(message: WhatsAppMessage) -> str:
    tid = wa_thread_id(message.customer_phone)
    received = meta_time(message.timestamp)

    stmt = (
        insert(MessageRecord)
        .values(
            whatsapp_message_id=message.message_id,
            phone_number_id=message.phone_number_id,
            customer_phone=message.customer_phone,
            message_type=message.message_type,
            content=message.text,
            meta_timestamp=received,
            thread_id=tid,
        )
        .on_conflict_do_nothing(index_elements=["whatsapp_message_id"])
        .returning(MessageRecord.id)
    )

    async with async_session() as session:
        conversation = await _ensure_conversation(session, tid, message.customer_phone)
        inserted = (await session.execute(stmt)).scalar_one_or_none()
        if inserted is None:
            # Un webhook repetido tampoco debe renovar ni rotar la sesión.
            await session.rollback()
            result = await session.execute(
                select(MessageRecord.status).where(
                    MessageRecord.whatsapp_message_id == message.message_id
                )
            )
            return result.scalar_one()

        if is_optout(message.text):
            await session.execute(text("""
                INSERT INTO whatsapp_followup_optouts(phone_number_id, customer_phone)
                VALUES (:pn, :phone)
                ON CONFLICT DO NOTHING
            """), {"pn": message.phone_number_id, "phone": message.customer_phone})

        if received is not None:
            await _attribute_followup(session, tid, received, message.message_id, conversation)

        await session.execute(text("""
            UPDATE whatsapp_followups
            SET status = 'cancelled', reason = 'new_inbound'
            WHERE thread_id = :tid AND status = 'pending' AND source_wamid <> :wamid
        """), {"tid": tid, "wamid": message.message_id})
        await session.commit()

    logger.info("Mensaje nuevo registrado: %s", message.message_id)
    return "new"


async def mark_processed(whatsapp_message_id: str) -> None:
    async with async_session() as session:
        await session.execute(
            update(MessageRecord)
            .where(MessageRecord.whatsapp_message_id == whatsapp_message_id)
            .values(status="processed")
        )
        await session.commit()