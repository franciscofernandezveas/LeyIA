import json

from sqlalchemy import text

from .connection import async_session


async def execute(sql, params=None):
    async with async_session.begin() as session:
        result = await session.execute(text(sql), params or {})
        return result.mappings().all() if result.returns_rows else []


async def opt_out(msg):
    params = {"pn": msg.phone_number_id, "phone": msg.customer_phone}
    async with async_session.begin() as session:
        await session.execute(
            text("""
                INSERT INTO whatsapp_followup_optouts(phone_number_id, customer_phone)
                VALUES (:pn, :phone)
                ON CONFLICT DO NOTHING
            """),
            params,
        )
        await session.execute(
            text("""
                UPDATE whatsapp_followups
                SET status = 'cancelled', reason = 'opt_out'
                WHERE phone_number_id = :pn
                  AND customer_phone = :phone
                  AND status = 'pending'
            """),
            params,
        )


async def schedule(msg, state, decision, due, expires):
    kind, _, body = decision
    await execute(
        """
        INSERT INTO whatsapp_followups(
            thread_id, session_id, phone_number_id, customer_phone,
            source_wamid, kind, body, scheduled_at, expires_at
        )
        SELECT :tid, :sid, :pn, :phone, :wamid, :kind, :body, :due, :expires
        WHERE NOT EXISTS (
            SELECT 1
            FROM whatsapp_followup_optouts
            WHERE phone_number_id = :pn AND customer_phone = :phone
        )
          AND EXISTS (
            SELECT 1
            FROM whatsapp_messages m
            WHERE m.whatsapp_message_id = :wamid
              AND m.meta_timestamp IS NOT NULL
              AND NOT EXISTS (
                SELECT 1
                FROM whatsapp_messages n
                WHERE n.thread_id = m.thread_id
                  AND n.whatsapp_message_id <> m.whatsapp_message_id
                  AND (n.created_at >= m.created_at OR n.meta_timestamp >= m.meta_timestamp)
              )
        )
        ON CONFLICT (thread_id, session_id) DO UPDATE SET
            source_wamid = excluded.source_wamid,
            kind = excluded.kind,
            body = excluded.body,
            scheduled_at = excluded.scheduled_at,
            expires_at = excluded.expires_at,
            status = 'pending',
            reason = NULL,
            attempt = 1,
            claimed_at = NULL,
            provider_message_id = NULL,
            sent_at = NULL,
            responded_at = NULL
        WHERE whatsapp_followups.status IN ('pending', 'cancelled', 'sent', 'expired', 'unknown')
          AND whatsapp_followups.source_wamid <> excluded.source_wamid
        """,
        dict(
            tid="wa-" + msg.customer_phone,
            sid=str(state["session_id"]),
            pn=msg.phone_number_id,
            phone=msg.customer_phone,
            wamid=msg.message_id,
            kind=kind,
            body=body,
            due=due,
            expires=expires,
        ),
    )


async def due_jobs():
    await execute("""
        UPDATE whatsapp_followups
        SET status = 'expired'
        WHERE status = 'pending' AND expires_at <= now()
    """)
    await execute("""
        UPDATE whatsapp_followups
        SET status = 'unknown', reason = 'interrupted_dispatch'
        WHERE status = 'processing' AND claimed_at < now() - interval '5 minutes'
    """)
    return await execute("""
        SELECT *
        FROM whatsapp_followups
        WHERE status = 'pending' AND scheduled_at <= now() AND expires_at > now()
        ORDER BY scheduled_at
        LIMIT 20
    """)


async def claim(job):
    rows = await execute(
        """
        UPDATE whatsapp_followups f
        SET status = 'processing', claimed_at = now()
        WHERE f.id = :id
          AND f.status = 'pending'
          AND f.source_wamid = :source
          AND f.attempt = :attempt
          AND f.scheduled_at <= clock_timestamp()
          AND f.expires_at > clock_timestamp()
          AND EXISTS (
            SELECT 1
            FROM conversations c
            WHERE c.id::text = f.session_id AND c.thread_id = f.thread_id
              AND c.closed_at IS NULL AND c.status = 'open'
          )
          AND NOT EXISTS (
            SELECT 1
            FROM whatsapp_followup_optouts o
            WHERE o.phone_number_id = f.phone_number_id
              AND o.customer_phone = f.customer_phone
          )
          AND EXISTS (
            SELECT 1
            FROM whatsapp_messages m
            WHERE m.whatsapp_message_id = f.source_wamid
              AND m.status = 'processed'
              AND m.meta_timestamp IS NOT NULL
              AND NOT EXISTS (
                SELECT 1
                FROM whatsapp_messages n
                WHERE n.thread_id = m.thread_id
                  AND n.whatsapp_message_id <> m.whatsapp_message_id
                  AND (n.created_at >= m.created_at OR n.meta_timestamp >= m.meta_timestamp)
              )
          )
        RETURNING f.id
        """,
        dict(id=job["id"], source=job["source_wamid"], attempt=job["attempt"]),
    )
    return bool(rows)


async def finish(job, status, reason=None, provider_id=None):
    async with async_session.begin() as session:
        result = await session.execute(
            text("""
                UPDATE whatsapp_followups
                SET status = :status,
                    reason = :reason,
                    provider_message_id = :pid,
                    sent_at = CASE WHEN :status = 'sent' THEN now() ELSE sent_at END
                WHERE id = :id
                  AND source_wamid = :source
                  AND attempt = :attempt
                  AND status = 'processing'
                RETURNING id, sent_at
            """),
            dict(
                id=job["id"],
                source=job["source_wamid"],
                attempt=job["attempt"],
                status=status,
                reason=reason,
                pid=provider_id,
            ),
        )
        row = result.mappings().one_or_none()
        if row is None or status != "sent":
            return row

        session_id = str(job["session_id"])
        thread_id = job["thread_id"]
        event = {
            "type": "followup_sent",
            "followup_id": str(row["id"]),
            "session_id": session_id,
            "thread_id": thread_id,
            "source_wamid": job["source_wamid"],
            "kind": job["kind"],
            "attempt": job["attempt"],
            "body": job["body"],
            "provider_message_id": provider_id,
            "sent_at": row["sent_at"].isoformat(),
        }
        audit = await session.execute(
            text("""
                UPDATE conversations
                SET metadata = jsonb_set(
                    COALESCE(metadata, '{}'::jsonb),
                    '{followup_events}',
                    COALESCE(metadata->'followup_events', '[]'::jsonb)
                        || CAST(:event AS jsonb),
                    true
                )
                WHERE id::text = :session_id
                  AND thread_id = :thread_id
            """),
            dict(
                session_id=session_id,
                thread_id=thread_id,
                event=json.dumps(event, ensure_ascii=False),
            ),
        )
        if audit.rowcount != 1:
            raise RuntimeError(
                f"No se pudo guardar la auditoría del follow-up {row['id']}"
            )
        return row


async def chain_next(job, delay_min, max_attempts, body):
    await execute(
        """
        UPDATE whatsapp_followups
        SET status = 'pending',
            claimed_at = NULL,
            provider_message_id = NULL,
            reason = NULL,
            scheduled_at = now() + make_interval(mins => :delay),
            attempt = attempt + 1,
            body = :body
        WHERE id = :id
          AND source_wamid = :source
          AND attempt = :attempt
          AND kind = 'generic'
          AND status = 'sent'
          AND responded_at IS NULL
          AND attempt < :max_attempts
          AND now() + make_interval(mins => :delay) < expires_at
        """,
        dict(
            id=job["id"],
            source=job["source_wamid"],
            attempt=job["attempt"],
            delay=delay_min,
            max_attempts=max_attempts,
            body=body,
        ),
    )


async def cancel(job, reason):
    await execute(
        """
        UPDATE whatsapp_followups
        SET status = 'cancelled', reason = :reason
        WHERE id = :id
          AND source_wamid = :source
          AND attempt = :attempt
          AND status = 'pending'
        """,
        dict(
            id=job["id"],
            source=job["source_wamid"],
            attempt=job["attempt"],
            reason=reason,
        ),
    )


async def still_current(job):
    rows = await execute(
        """
        SELECT f.id
        FROM whatsapp_followups f
        JOIN whatsapp_messages m ON m.whatsapp_message_id = f.source_wamid
        WHERE f.id = :id
          AND f.source_wamid = :source
          AND f.attempt = :attempt
          AND f.status = 'processing'
          AND f.expires_at > clock_timestamp()
          AND EXISTS (
            SELECT 1
            FROM conversations c
            WHERE c.id::text = f.session_id AND c.thread_id = f.thread_id
              AND c.closed_at IS NULL AND c.status = 'open'
          )
          AND NOT EXISTS (
            SELECT 1
            FROM whatsapp_followup_optouts o
            WHERE o.phone_number_id = f.phone_number_id
              AND o.customer_phone = f.customer_phone
          )
          AND NOT EXISTS (
            SELECT 1
            FROM whatsapp_messages n
            WHERE n.thread_id = m.thread_id
              AND n.whatsapp_message_id <> m.whatsapp_message_id
              AND (n.created_at >= m.created_at OR n.meta_timestamp >= m.meta_timestamp)
          )
        """,
        dict(id=job["id"], source=job["source_wamid"], attempt=job["attempt"]),
    )
    return bool(rows)