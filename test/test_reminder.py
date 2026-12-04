"""Pruebas de integración de recordatorios con servicios simulados."""

import ast
import asyncio
import importlib.util
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stub_module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize("params", [None, [], ["Juan", "15:00"]])
def test_send_template(monkeypatch, params):
    normalize = Mock(return_value="56900000000")
    stub_module(
        monkeypatch,
        "_wa_test.config",
        ACCESS_TOKEN="",
        API_VERSION="v1",
        PHONE_NUMBER_ID="123",
    )
    stub_module(
        monkeypatch,
        "_wa_test.normalizer",
        _normalize_phone=normalize,
    )
    client = load_file("_wa_test.client", "integrations/whatsapp/client.py")
    response = {"messages": [{"id": "wamid.test"}]}
    post = AsyncMock(return_value=response)
    monkeypatch.setattr(client, "_post", post)

    result = asyncio.run(
        client.send_template("+56 9 0000 0000", "cita", body_params=params)
    )

    assert result == response
    normalize.assert_called_once_with("+56 9 0000 0000")

    template = {
        "name": "cita",
        "language": {"code": "es", "policy": "deterministic"},
    }
    if params:
        template["components"] = [{
            "type": "body",
            "parameters": [{"type": "text", "text": value} for value in params],
        }]

    post.assert_awaited_once_with({
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": "56900000000",
        "type": "template",
        "template": template,
    })


def test_reagendar_limpia_marca(monkeypatch):
    monkeypatch.delenv("GOOGLE_CALENDAR_CREDENTIALS_JSON", raising=False)
    monkeypatch.delenv("GOOGLE_CALENDAR_TOKEN_JSON", raising=False)
    calendar = load_file("_calendar_test", "tools/google_calendar.py")

    start = datetime(2030, 1, 7, 11, tzinfo=calendar.TZ)
    end = start + timedelta(minutes=calendar.DURACION_MIN)
    api = Mock()
    patch = api.events.return_value.patch
    patch.return_value.execute.return_value = {
        "id": "event-test",
        "start": {"dateTime": start.isoformat()},
        "end": {"dateTime": end.isoformat()},
    }
    monkeypatch.setattr(calendar, "_api_resource", lambda: api)
    monkeypatch.setattr(calendar, "primer_dia_agendable", start.date)

    result = calendar.reagendar_evento("event-test", start)

    assert result.evento_id == "event-test"
    patch.assert_called_once_with(
        calendarId=calendar.CALENDAR_ID,
        eventId="event-test",
        conferenceDataVersion=1,
        sendUpdates="all",
        body={
            "start": {"dateTime": start.isoformat(), "timeZone": str(calendar.TZ)},
            "end": {"dateTime": end.isoformat(), "timeZone": str(calendar.TZ)},
            "extendedProperties": {"private": {"recordatorio_enviado": ""}},
        },
    )


def test_lifespan_arranca_y_cancela_workers(monkeypatch):
    started = set()
    stopped = set()

    async def worker(name):
        started.add(name)
        try:
            await asyncio.Event().wait()
        finally:
            stopped.add(name)

    stub_module(
        monkeypatch,
        "integrations.whatsapp.handler",
        reaper_loop=lambda: worker("reaper"),
    )
    stub_module(
        monkeypatch,
        "integrations.whatsapp.followup_worker",
        followup_loop=lambda: worker("followups"),
    )
    stub_module(
        monkeypatch,
        "integrations.whatsapp.reminders",
        reminder_loop=lambda: worker("reminders"),
    )

    # Carga el lifespan real sin inicializar el grafo, Auth ni Supabase.
    source = ast.parse((ROOT / "api.py").read_text(encoding="utf-8"))
    function = next(
        node for node in source.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "lifespan"
    )
    namespace = {
        "asynccontextmanager": asynccontextmanager,
        "asyncio": asyncio,
        "logger": logging.getLogger(__name__),
        "os": os,
        "FastAPI": object,
        "LANGSMITH_ENABLED": False,
        "AGENT_AVAILABLE": True,
    }
    isolated_source = ast.Module(body=[function], type_ignores=[])
    exec(compile(isolated_source, "api.py", "exec"), namespace)

    expected = {"reaper", "followups", "reminders"}

    async def scenario():
        async with namespace["lifespan"](object()):
            await asyncio.sleep(0)
            assert started == expected
            assert not stopped
        assert stopped == expected

    asyncio.run(scenario())