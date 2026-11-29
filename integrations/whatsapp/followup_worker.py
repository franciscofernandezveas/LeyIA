import asyncio
import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from agent_runtime import graph_config, in_executor, state_values, pending_interrupts
from . import followup as policy
from .db import followup_repository as repo
from .client import send_followup_text
from .config import PHONE_NUMBER_ID

logger = logging.getLogger(__name__)


async def schedule_followup(msg, reply):
    if not policy.enabled() or msg.phone_number_id != PHONE_NUMBER_ID:
        return
    state = reply.get('followup_state') or {}
    decision = policy.plan(state)
    inbound = policy.meta_time(msg.timestamp)
    if not decision or not inbound:
        return
    times = policy.schedule_times(inbound, datetime.now(timezone.utc), decision[1])
    if times:
        if decision[0].startswith('booking:'):
            deadline = policy.booking_deadline(state)
            if not deadline or times[0] >= deadline:
                return
            times = (times[0], min(times[1], deadline))
        await repo.schedule(msg, state, decision, *times)


async def process(job):
    from .handler import _locks
    if job['phone_number_id'] != PHONE_NUMBER_ID:
        return
    async with _locks.setdefault(job['customer_phone'], asyncio.Lock()):
        if not policy.enabled():
            return
        now = datetime.now(timezone.utc)
        if not 9 <= now.astimezone(ZoneInfo('America/Santiago')).hour < 20:
            return
        config = graph_config(job['thread_id'], user_id=job['customer_phone'], channel='whatsapp')
        state = await in_executor(state_values, config)
        decision = policy.plan(state or {})
        if (not decision or decision[0] != job['kind'] or str(state.get('session_id')) != job['session_id'] or await in_executor(pending_interrupts, config)):
            await repo.cancel(job, 'state_changed')
            return
        if not await repo.claim(job):
            await repo.cancel(job, "not_eligible_at_claim")
            return
        if not await repo.still_current(job) or not policy.enabled() or datetime.now(timezone.utc) >= job['expires_at']:
            await repo.finish(job, 'cancelled', 'window_or_disabled')
            return
        try:
            result = await send_followup_text(job['customer_phone'], job['body'])
            pid = (result.get('messages') or [{}])[0].get('id')
            await repo.finish(job, 'sent' if pid else 'unknown', provider_id=pid)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception('Followup dispatch uncertain: %s', job['id'])
            await repo.finish(job, 'unknown', 'dispatch_error')


async def followup_loop():
    while True:
        try:
            if policy.enabled():
                for job in await repo.due_jobs():
                    await process(job)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception('Followup worker failed')
        await asyncio.sleep(60)
