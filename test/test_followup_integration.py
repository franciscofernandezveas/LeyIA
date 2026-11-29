"""Pruebas aisladas del worker real; sin DB, Meta, LangGraph ni .env."""
import asyncio
import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'integrations' / 'whatsapp'
NOW = datetime(2026, 11, 28, 15, tzinfo=timezone.utc)
PHONE = '56900000000'

class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

@pytest.fixture
def env(monkeypatch):
    # Carga los archivos reales en un namespace aislado; no importa api.py.
    def stub(name, **attrs):
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, m)
        spec.loader.exec_module(m)
        return m
    pkg = '_fu_test'
    stub(pkg, __path__=[str(BASE)])
    db = stub(pkg+'.db', __path__=[])
    repo = stub(pkg+'.db.followup_repository', **{k:AsyncMock() for k in ('schedule','cancel','claim','still_current','finish','due_jobs')})
    db.followup_repository = repo
    repo.claim.return_value = True
    repo.still_current.return_value = True
    repo.due_jobs.return_value = []
    client = stub(pkg+'.client', send_followup_text=AsyncMock(return_value={'messages':[{'id':'wamid.test'}]}))
    stub(pkg+'.config', PHONE_NUMBER_ID='test-pn')
    stub(pkg+'.handler', _locks={})
    state = dict(session_id='s1', urgency='media', followup_risk=False, route='agendar_asesoria', booking_stage='captura_email', agenda_started_en=NOW.isoformat())
    runtime = stub('agent_runtime', graph_config=Mock(return_value={}), state_values=Mock(return_value=state), pending_interrupts=Mock(return_value=[]))
    async def executor(fn,*args): return fn(*args)
    runtime.in_executor = executor
    policy = load(pkg+'.followup', BASE/'followup.py')
    worker = load(pkg+'.followup_worker', BASE/'followup_worker.py')
    monkeypatch.setattr(policy,'enabled',lambda:True)
    monkeypatch.setattr(policy,'datetime',Clock)
    monkeypatch.setattr(worker,'datetime',Clock)
    msg = SimpleNamespace(phone_number_id='test-pn',customer_phone=PHONE,message_id='in1',timestamp=str(int(NOW.timestamp())))
    job = dict(id='j1',phone_number_id='test-pn',customer_phone=PHONE,thread_id='wa-'+PHONE,session_id='s1',kind='booking:captura_email',body='Recordatorio',expires_at=NOW+timedelta(hours=1),source_wamid='in1')
    return SimpleNamespace(w=worker,p=policy,r=repo,c=client,rt=runtime,s=state,msg=msg,j=job)

def run(coro): return asyncio.run(coro)

def test_schedule(env):
    e=env; run(e.w.schedule_followup(e.msg,{'followup_state':e.s}))
    args=e.r.schedule.await_args.args
    assert args[2][0]=='booking:captura_email'
    assert args[3]==NOW+timedelta(minutes=30)
    assert args[4]==NOW+timedelta(hours=2)

@pytest.mark.parametrize('change', [{'closed':True},{'followup_risk':True},{'booking':{'id':'test'}},{'urgency':'alta'}])
def test_schedule_exclusions(env,change):
    e=env; e.s.update(change); run(e.w.schedule_followup(e.msg,{'followup_state':e.s})); e.r.schedule.assert_not_awaited()

def test_disabled(env,monkeypatch):
    e=env; monkeypatch.setattr(e.p,'enabled',lambda:False)
    run(e.w.schedule_followup(e.msg,{'followup_state':e.s})); run(e.w.process(e.j))
    e.r.schedule.assert_not_awaited(); e.c.send_followup_text.assert_not_awaited()

def test_invalid_timestamp(env):
    e=env; e.msg.timestamp=''; run(e.w.schedule_followup(e.msg,{'followup_state':e.s})); e.r.schedule.assert_not_awaited()

def test_send(env):
    e=env; run(e.w.process(e.j)); e.c.send_followup_text.assert_awaited_once_with(PHONE,'Recordatorio'); e.r.finish.assert_awaited_once_with(e.j,'sent',provider_id='wamid.test')

@pytest.mark.parametrize('change',[{'closed':True},{'session_id':'other'},{'booking_stage':'captura_nombre'}])
def test_changed_state(env,change):
    e=env; e.s.update(change); run(e.w.process(e.j)); e.r.cancel.assert_awaited_once_with(e.j,'state_changed'); e.c.send_followup_text.assert_not_awaited()

def test_hitl(env):
    e=env; e.rt.pending_interrupts.return_value=['pending']; run(e.w.process(e.j)); e.c.send_followup_text.assert_not_awaited()

def test_claim_denied(env):
    e=env; e.r.claim.return_value=False; run(e.w.process(e.j)); e.c.send_followup_text.assert_not_awaited()

def test_new_inbound_after_claim(env):
    e=env; e.r.still_current.return_value=False; run(e.w.process(e.j)); e.c.send_followup_text.assert_not_awaited(); e.r.finish.assert_awaited_once_with(e.j,'cancelled','window_or_disabled')

def test_expired(env):
    e=env; e.j['expires_at']=NOW; run(e.w.process(e.j)); e.c.send_followup_text.assert_not_awaited()

def test_timeout(env):
    e=env; e.c.send_followup_text.side_effect=TimeoutError; run(e.w.process(e.j)); e.c.send_followup_text.assert_awaited_once(); e.r.finish.assert_awaited_once_with(e.j,'unknown','dispatch_error')

def test_missing_wamid(env):
    e=env; e.c.send_followup_text.return_value={}; run(e.w.process(e.j)); e.r.finish.assert_awaited_once_with(e.j,'unknown',provider_id=None)

def test_wrong_phone_number_id(env):
    e=env; e.j['phone_number_id']='other'; run(e.w.process(e.j)); e.c.send_followup_text.assert_not_awaited()

def test_duplicate_claim(env):
    e=env; e.r.claim.side_effect=[True,False]; run(e.w.process(e.j)); run(e.w.process(e.j)); e.c.send_followup_text.assert_awaited_once()
