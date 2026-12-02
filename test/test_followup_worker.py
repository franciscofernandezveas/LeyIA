"""test/test_followup_worker.py — Fase 1: lógica del worker con fakes.

Requiere: pytest-asyncio
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from integrations.whatsapp import followup as policy
from integrations.whatsapp import followup_worker as w
from integrations.whatsapp.db import followup_repository as repo


async def _async_return(value):
    return value


# ------------------------------------------------------------------ helpers

def eligible(**over):
    state = {
        "session_id": "sess-1",
        "closed": False,
        "followup_risk": False,
        "urgency": "baja",
        "intake_respuestas": {},
    }
    state.update(over)
    return state


def make_msg(minutes_ago=1, text="hola", phone="56912345678"):
    inbound = datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    msg = SimpleNamespace(
        phone_number_id=w.PHONE_NUMBER_ID,
        customer_phone=phone,
        message_id="wamid.test.1",
        timestamp=str(int(inbound.timestamp())),
        text=text,
    )
    return msg, inbound


class RepoSpy:
    def __init__(self, claim_result=True, still_current_result=True):
        self.calls = []
        self.claim_result = claim_result
        self.still_current_result = still_current_result

    async def schedule(self, msg, state, decision, due, expires):
        self.calls.append(("schedule", decision, due, expires))

    async def claim(self, job):
        self.calls.append(("claim",))
        return self.claim_result

    async def still_current(self, job):
        self.calls.append(("still_current",))
        return self.still_current_result

    async def finish(self, job, status, reason=None, provider_id=None):
        self.calls.append(("finish", status, reason))

    async def cancel(self, job, reason):
        self.calls.append(("cancel", reason))

    async def chain_next(self, job, delay_min, max_attempts, body):
        self.calls.append(("chain_next", delay_min, max_attempts, body))

    def kinds(self):
        return [c[0] for c in self.calls]


@pytest.fixture
def repo_spy(monkeypatch):
    spy = RepoSpy()
    for name in ("schedule", "claim", "still_current", "finish", "cancel", "chain_next"):
        monkeypatch.setattr(repo, name, getattr(spy, name))
    return spy


@pytest.fixture
def runtime_fake(monkeypatch):
    box = {"state": eligible(route="respuestas_faq"), "interrupts": []}

    async def fake_exec(fn, *a, **k):
        return fn(*a, **k)

    monkeypatch.setattr(w, "in_executor", fake_exec)
    monkeypatch.setattr(w, "graph_config", lambda *a, **k: {"fake": True})
    monkeypatch.setattr(w, "state_values", lambda cfg: box["state"])
    monkeypatch.setattr(w, "pending_interrupts", lambda cfg: box["interrupts"])

    import integrations.whatsapp.handler as handler
    monkeypatch.setattr(handler, "_locks", {})

    return box


# ------------------------------------------------------------------ schedule_followup

class TestScheduleFollowup:
    @pytest.mark.asyncio
    async def test_generic_ancla_al_inbound(self, repo_spy):
        msg, inbound = make_msg(minutes_ago=1)
        reply = {"followup_state": eligible(route="respuestas_faq")}

        await w.schedule_followup(msg, reply)

        assert repo_spy.kinds() == ["schedule"]
        _, decision, due, expires = repo_spy.calls[0]
        assert decision[0] == "generic"
        assert abs(expires - (inbound + timedelta(hours=22))) < timedelta(seconds=2)
        assert abs(due - (inbound + timedelta(minutes=policy.GENERIC_DELAY_MIN))) < timedelta(seconds=2)

    @pytest.mark.asyncio
    async def test_booking_ancla_a_now_y_trunca_expires_al_deadline(self, repo_spy, monkeypatch):
        monkeypatch.delenv("AGENDA_CAPTURA_TTL_HORAS", raising=False)
        msg, inbound = make_msg(minutes_ago=1)
        started = datetime.now(timezone.utc)
        reply = {"followup_state": eligible(
            route="agendar_asesoria",
            booking_stage="captura_email",
            agenda_started_en=started.isoformat(),
        )}

        await w.schedule_followup(msg, reply)

        _, decision, due, expires = repo_spy.calls[0]
        assert decision[0] == "booking:captura_email"
        assert abs(due - (datetime.now(timezone.utc) + timedelta(minutes=30))) < timedelta(minutes=1)
        assert abs(expires - (started + timedelta(hours=2))) < timedelta(seconds=5)

    @pytest.mark.asyncio
    async def test_farewell_bloquea_generic(self, repo_spy):
        msg, _ = make_msg(text="¡muchas gracias!")
        await w.schedule_followup(msg, {"followup_state": eligible()})
        assert repo_spy.calls == []

    @pytest.mark.asyncio
    async def test_farewell_NO_bloquea_booking(self, repo_spy):
        msg, _ = make_msg(text="gracias")
        reply = {"followup_state": eligible(
            route="agendar_asesoria",
            booking_stage="captura_email",
            agenda_started_en=datetime.now(timezone.utc).isoformat(),
        )}
        await w.schedule_followup(msg, reply)
        assert repo_spy.kinds() == ["schedule"]

    @pytest.mark.asyncio
    async def test_ventana_agotada(self, repo_spy):
        msg, _ = make_msg(minutes_ago=23 * 60)
        await w.schedule_followup(msg, {"followup_state": eligible()})
        assert repo_spy.calls == []

    @pytest.mark.asyncio
    async def test_booking_deadline_pasado(self, repo_spy):
        msg, _ = make_msg(minutes_ago=1)
        started = datetime.now(timezone.utc) - timedelta(hours=3)
        reply = {"followup_state": eligible(
            route="agendar_asesoria",
            booking_stage="propuesta",
            agenda_started_en=started.isoformat(),
        )}
        await w.schedule_followup(msg, reply)
        assert repo_spy.calls == []

    @pytest.mark.asyncio
    async def test_contacto_no_habilitado(self, repo_spy, monkeypatch):
        monkeypatch.setattr(policy, "FOLLOWUP_ALLOWED_PHONES", frozenset({"56999999999"}))
        msg, _ = make_msg(phone="56912345678")
        await w.schedule_followup(msg, {"followup_state": eligible()})
        assert repo_spy.calls == []

    @pytest.mark.asyncio
    async def test_excluido_no_agenda(self, repo_spy):
        msg, _ = make_msg()
        await w.schedule_followup(msg, {"followup_state": eligible(urgency="alta")})
        assert repo_spy.calls == []

    @pytest.mark.asyncio
    async def test_reply_sin_followup_state(self, repo_spy):
        msg, _ = make_msg()
        await w.schedule_followup(msg, {"text": "..."})
        assert repo_spy.calls == []


# ------------------------------------------------------------------ process()

def make_job(kind="generic", session_id="sess-1"):
    return {
        "id": "job-1",
        "phone_number_id": w.PHONE_NUMBER_ID,
        "customer_phone": "56912345678",
        "thread_id": "wa-56912345678",
        "session_id": session_id,
        "source_wamid": "wamid.test.1",
        "kind": kind,
        "body": "body",
        "attempt": 1,
        "expires_at": datetime.now(timezone.utc) + timedelta(hours=1),
    }


class TestProcess:
    @pytest.mark.asyncio
    async def test_happy_path_generic_encadena(self, repo_spy, runtime_fake, monkeypatch):
        monkeypatch.setattr(
            w, "send_followup_text",
            lambda to, body: _async_return({"messages": [{"id": "wamid.out.1"}]}),
        )
        await w.process(make_job(kind="generic"))
        assert ("finish", "sent", None) in repo_spy.calls
        assert ("chain_next", policy.GENERIC_CHAIN_DELAY_MIN,
                policy.GENERIC_MAX_ATTEMPTS, policy.GENERIC_BODY_2) in repo_spy.calls

    @pytest.mark.asyncio
    async def test_kind_no_generic_NO_encadena(self, repo_spy, runtime_fake, monkeypatch):
        runtime_fake["state"] = eligible(route="handoff_choice", handoff_choice_pending=True)
        monkeypatch.setattr(
            w, "send_followup_text",
            lambda to, body: _async_return({"messages": [{"id": "w"}]}),
        )
        await w.process(make_job(kind="handoff"))
        assert "chain_next" not in repo_spy.kinds()

    @pytest.mark.asyncio
    async def test_send_sin_pid_no_encadena(self, repo_spy, runtime_fake, monkeypatch):
        monkeypatch.setattr(
            w, "send_followup_text",
            lambda to, body: _async_return({"messages": [{}]}),
        )
        await w.process(make_job())
        assert ("finish", "unknown", None) in repo_spy.calls
        assert "chain_next" not in repo_spy.kinds()

    @pytest.mark.asyncio
    async def test_estado_cerrado_cancela(self, repo_spy, runtime_fake):
        runtime_fake["state"] = eligible(closed=True)
        await w.process(make_job())
        assert ("cancel", "state_changed") in repo_spy.calls
        assert "claim" not in repo_spy.kinds()

    @pytest.mark.asyncio
    async def test_sesion_distinta_cancela(self, repo_spy, runtime_fake):
        await w.process(make_job(session_id="otra-sesion"))
        assert ("cancel", "state_changed") in repo_spy.calls

    @pytest.mark.asyncio
    async def test_interrupt_pendiente_cancela(self, repo_spy, runtime_fake):
        runtime_fake["interrupts"] = [{"tipo": "aprobacion_agendamiento"}]
        await w.process(make_job(kind="generic", session_id=runtime_fake["state"]["session_id"]))
        assert ("cancel", "state_changed") in repo_spy.calls

    @pytest.mark.asyncio
    async def test_claim_denegado(self, monkeypatch, repo_spy, runtime_fake):
        spy2 = RepoSpy(claim_result=False)
        for name in ("claim", "cancel", "still_current", "finish", "chain_next"):
            monkeypatch.setattr(repo, name, getattr(spy2, name))
        await w.process(make_job())
        assert ("cancel", "not_eligible_at_claim") in spy2.calls

    @pytest.mark.asyncio
    async def test_ya_no_vigente(self, monkeypatch, repo_spy, runtime_fake):
        spy2 = RepoSpy(still_current_result=False)
        for name in ("claim", "cancel", "still_current", "finish", "chain_next"):
            monkeypatch.setattr(repo, name, getattr(spy2, name))
        await w.process(make_job())
        assert ("finish", "cancelled", "window_or_disabled") in spy2.calls

    @pytest.mark.asyncio
    async def test_excepcion_de_envio_marca_unknown(self, repo_spy, runtime_fake, monkeypatch):
        async def boom(to, body):
            raise RuntimeError("Meta 500")
        monkeypatch.setattr(w, "send_followup_text", boom)
        await w.process(make_job())
        assert ("finish", "unknown", "dispatch_error") in repo_spy.calls
        assert "chain_next" not in repo_spy.kinds()
