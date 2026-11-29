from sqlalchemy import text
from .connection import async_session


async def execute(sql, params=None):
    async with async_session.begin() as session:
        result = await session.execute(text(sql), params or {})
        return result.mappings().all() if result.returns_rows else []


async def opt_out(msg):
    async with async_session.begin() as session:
        p = {"pn": msg.phone_number_id, "phone": msg.customer_phone}
        await session.execute(text("""INSERT INTO whatsapp_followup_optouts(phone_number_id,customer_phone)
            VALUES (:pn,:phone) ON CONFLICT DO NOTHING"""), p)
        await session.execute(text("""UPDATE whatsapp_followups SET status='cancelled',reason='opt_out'
            WHERE phone_number_id=:pn AND customer_phone=:phone AND status='pending'"""), p)


async def schedule(msg, state, decision, due, expires):
    kind, _, body = decision
    await execute("""INSERT INTO whatsapp_followups(thread_id,session_id,phone_number_id,customer_phone,source_wamid,kind,body,scheduled_at,expires_at)
        SELECT :tid,:sid,:pn,:phone,:wamid,:kind,:body,:due,:expires
        WHERE NOT EXISTS (SELECT 1 FROM whatsapp_followup_optouts WHERE phone_number_id=:pn AND customer_phone=:phone)
        AND EXISTS (SELECT 1 FROM whatsapp_messages m WHERE m.whatsapp_message_id=:wamid AND m.meta_timestamp IS NOT NULL
            AND NOT EXISTS (SELECT 1 FROM whatsapp_messages n WHERE n.thread_id=m.thread_id AND n.whatsapp_message_id<>m.whatsapp_message_id
            AND (n.created_at>=m.created_at OR n.meta_timestamp>=m.meta_timestamp)))
        ON CONFLICT(thread_id,session_id) DO UPDATE SET source_wamid=excluded.source_wamid,kind=excluded.kind,body=excluded.body,
            scheduled_at=excluded.scheduled_at,expires_at=excluded.expires_at,status='pending',reason=NULL
        WHERE whatsapp_followups.status IN ('pending','cancelled') AND whatsapp_followups.claimed_at IS NULL
          AND whatsapp_followups.source_wamid<>excluded.source_wamid""",
        dict(tid='wa-'+msg.customer_phone,sid=str(state['session_id']),pn=msg.phone_number_id,phone=msg.customer_phone,wamid=msg.message_id,kind=kind,body=body,due=due,expires=expires))


async def due_jobs():
    await execute("""UPDATE whatsapp_followups SET status='expired' WHERE status='pending' AND expires_at<=now()""")
    await execute("""UPDATE whatsapp_followups SET status='unknown',reason='interrupted_dispatch' WHERE status='processing' AND claimed_at<now()-interval '5 minutes'""")
    return await execute("""SELECT * FROM whatsapp_followups WHERE status='pending' AND scheduled_at<=now() AND expires_at>now() ORDER BY scheduled_at LIMIT 20""")


async def claim(job):
    rows = await execute("""UPDATE whatsapp_followups f SET status='processing',claimed_at=now()
        WHERE f.id=:id AND f.status='pending' AND f.source_wamid=:source AND f.expires_at>clock_timestamp()
        AND EXISTS (SELECT 1 FROM conversations c WHERE c.id::text=f.session_id AND c.thread_id=f.thread_id AND c.closed_at IS NULL AND c.status='open')
        AND NOT EXISTS (SELECT 1 FROM whatsapp_followup_optouts o WHERE o.phone_number_id=f.phone_number_id AND o.customer_phone=f.customer_phone)
        AND EXISTS (SELECT 1 FROM whatsapp_messages m WHERE m.whatsapp_message_id=f.source_wamid AND m.status='processed' AND m.meta_timestamp IS NOT NULL
            AND NOT EXISTS (SELECT 1 FROM whatsapp_messages n WHERE n.thread_id=m.thread_id AND n.whatsapp_message_id<>m.whatsapp_message_id
            AND (n.created_at>=m.created_at OR n.meta_timestamp>=m.meta_timestamp)))
        RETURNING f.id""", dict(id=job['id'],source=job['source_wamid']))
    return bool(rows)


async def finish(job, status, reason=None, provider_id=None):
    await execute("""UPDATE whatsapp_followups SET status=:status,reason=:reason,provider_message_id=:pid,
        sent_at=CASE WHEN :status='sent' THEN now() ELSE sent_at END
        WHERE id=:id AND source_wamid=:source AND status='processing'""",
        dict(id=job['id'],source=job['source_wamid'],status=status,reason=reason,pid=provider_id))


async def cancel(job, reason):
    await execute("""UPDATE whatsapp_followups SET status='cancelled',reason=:reason WHERE id=:id AND source_wamid=:source AND status='pending'""", dict(id=job['id'],source=job['source_wamid'],reason=reason))


async def still_current(job):
    rows = await execute("""SELECT f.id FROM whatsapp_followups f
        JOIN whatsapp_messages m ON m.whatsapp_message_id=f.source_wamid
        WHERE f.id=:id AND f.status='processing' AND f.expires_at>clock_timestamp()
        AND EXISTS (SELECT 1 FROM conversations c WHERE c.id::text=f.session_id AND c.thread_id=f.thread_id AND c.closed_at IS NULL AND c.status='open')
        AND NOT EXISTS (SELECT 1 FROM whatsapp_followup_optouts o WHERE o.phone_number_id=f.phone_number_id AND o.customer_phone=f.customer_phone)
        AND NOT EXISTS (SELECT 1 FROM whatsapp_messages n WHERE n.thread_id=m.thread_id AND n.whatsapp_message_id<>m.whatsapp_message_id
            AND (n.created_at>=m.created_at OR n.meta_timestamp>=m.meta_timestamp))""", {"id":job['id']})
    return bool(rows)
