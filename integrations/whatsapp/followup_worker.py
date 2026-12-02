import asyncio
import logging
from datetime import datetime, timezone

from agent_runtime import graph_config, in_executor, pending_interrupts, state_values

from . import followup as policy
from .client import send_followup_text
from .config import PHONE_NUMBER_ID
from .db import followup_repository as repo


logger = logging.getLogger(__name__)


async def schedule_followup(msg, reply):
    if not policy.enabled():
        logger.debug("[FOLLOWUP] skipped: disabled")
        return
    if msg.phone_number_id != PHONE_NUMBER_ID:
        logger.info("[FOLLOWUP] skipped: phone_number_id_mismatch")
        return
    if not policy.contact_enabled(msg.customer_phone):
        return

    state = reply.get("followup_state") or {}
    decision = policy.plan(state)
    if not decision:
        logger.info(
            "[FOLLOWUP] skipped: %s",
            policy.exclusion_reason(state) or "no_eligible_stage_or_route",
        )
        return
    if decision[0] == "generic" and policy.is_farewell(msg.text):
        logger.info("[FOLLOWUP] skipped: farewell")
        return

    inbound = policy.meta_time(msg.timestamp)
    if not inbound:
        logger.info("[FOLLOWUP] skipped: invalid_meta_timestamp")
        return

    now = datetime.now(timezone.utc)
    delay_base = inbound if decision[0] == "generic" else now
    times = policy.schedule_times(inbound, delay_base, decision[1])
    if not times or now >= times[1]:
        logger.info("[FOLLOWUP] skipped: insufficient_whatsapp_window")
        return

    if decision[0].startswith("booking:"):
        deadline = policy.booking_deadline(state)
        if not deadline or times[0] >= deadline:
            logger.info("[FOLLOWUP] skipped: booking_deadline_missing_or_too_close")
            return
        times = (times[0], min(times[1], deadline))

    await repo.schedule(msg, state, decision, *times)
    # El repositorio puede omitir el INSERT por opt-out, actividad o conflicto.
    logger.info(
        "[FOLLOWUP] schedule evaluated: kind=%s due=%s expires=%s; verify database",
        decision[0],
        *times,
    )


async def process(job):
    from .handler import _locks

    if (
        job["phone_number_id"] != PHONE_NUMBER_ID
        or not policy.contact_enabled(job["customer_phone"])
    ):
        return

    async with _locks.setdefault(job["customer_phone"], asyncio.Lock()):
        if not policy.enabled():
            return

        config = graph_config(
            job["thread_id"],
            user_id=job["customer_phone"],
            channel="whatsapp",
        )
        state = await in_executor(state_values, config)
        decision = policy.plan(state or {})
        if (
            not decision
            or decision[0] != job["kind"]
            or str(state.get("session_id")) != job["session_id"]
            or await in_executor(pending_interrupts, config)
        ):
            logger.info("[FOLLOWUP] cancelled: state_changed or pending_interrupt")
            await repo.cancel(job, "state_changed")
            return

        if not await repo.claim(job):
            logger.info("[FOLLOWUP] claim denied")
            await repo.cancel(job, "not_eligible_at_claim")
            return

        if (
            not await repo.still_current(job)
            or not policy.enabled()
            or datetime.now(timezone.utc) >= job["expires_at"]
        ):
            await repo.finish(job, "cancelled", "window_or_disabled")
            return

        try:
            result = await send_followup_text(job["customer_phone"], job["body"])
            pid = (result.get("messages") or [{}])[0].get("id")
            await repo.finish(job, "sent" if pid else "unknown", provider_id=pid)
            logger.info("[FOLLOWUP] dispatch result: %s", "sent" if pid else "unknown")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Followup dispatch uncertain: %s", job["id"])
            await repo.finish(job, "unknown", "dispatch_error")
        else:
            if pid and job["kind"] == "generic":
                await repo.chain_next(
                    job,
                    policy.GENERIC_CHAIN_DELAY_MIN,
                    policy.GENERIC_MAX_ATTEMPTS,
                    policy.GENERIC_BODY_2,
                )


async def followup_loop():
    while True:
        try:
            if policy.enabled():
                for job in await repo.due_jobs():
                    await process(job)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Followup worker failed")
        await asyncio.sleep(60)