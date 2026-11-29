"""Tests E2E del flujo de booking."""
import copy
from datetime import datetime, timedelta

import pytest
from graph.builder import agent_graph
from langchain_core.messages import HumanMessage

from tools.google_calendar import horarios_disponibles


def test_booking_golden_path():
    thread_id = "+56900000000"
    config = {"configurable": {"thread_id": thread_id}}

    agent_graph.update_state(config, {
        "query": "",
        "messages": [],
        "lead_nombre": None,
        "lead_email": None,
        "lead_modalidad": None,
        "booking_stage": None,
        "slots_propuestos": [],
        "booking_match": None,
        "booking": None,
    }, as_node="__start__")

    def step(query):
        current = copy.deepcopy(agent_graph.get_state(config).values)
        current["messages"].append(HumanMessage(content=query))
        current["query"] = query
        out = agent_graph.invoke(current, config=config)
        return out

    r1 = step("Quiero agendar una hora")
    state = agent_graph.get_state(config).values
    assert state.get("booking_stage") == "captura_nombre"

    step("Juan Pérez")
    state = agent_graph.get_state(config).values
    assert state.get("lead_nombre")
    assert state.get("booking_stage") == "captura_email"

    step("juan@test.com")
    state = agent_graph.get_state(config).values
    assert state.get("lead_email")
    assert state.get("booking_stage") == "captura_modalidad"

    r4 = step("Online")
    state = agent_graph.get_state(config).values
    assert state.get("lead_modalidad")
    assert state.get("slots_propuestos")
    assert state.get("booking_stage") == "propuesta"
    assert r4.get("response_interactive") is not None

    r5 = step("1")
    assert (r5.get("booking_match") is not None) or (r5.get("booking") is not None)


def test_booking_idempotente_doble_confirmacion():
    """Simula doble submit / Reaper: segundo procesamiento no duplica."""
    thread_id = "+56900000099"
    config = {"configurable": {"thread_id": thread_id}}

    agent_graph.update_state(config, {
        "query": "",
        "messages": [],
        "lead_nombre": "Juan",
        "lead_email": "juan@test.com",
        "lead_modalidad": "online",
        "booking_stage": "propuesta",
        "slots_propuestos": [],
        "booking_match": None,
        "booking": None,
    }, as_node="__start__")

    # Obtener un slot realmente disponible
    hoy = datetime.now().date()
    slot_real = None
    for delta in range(1, 14):
        slots = horarios_disponibles(hoy + timedelta(days=delta))
        if slots:
            slot_real = slots[0].isoformat()
            break

    assert slot_real is not None, "No hay slots disponibles en Calendar para el test"

    def step(query, extra=None):
        current = copy.deepcopy(agent_graph.get_state(config).values)
        current["messages"].append(HumanMessage(content=query))
        current["query"] = query
        if extra:
            current.update(extra)
        out = agent_graph.invoke(current, config=config)
        return out

    # Simular que ya hay slots propuestos y elige opción 1
    out1 = step("1", {"slots_propuestos": [slot_real], "booking_match": 0})

    # Simular re-proceso del mismo mensaje (Reaper)
    out2 = step("1", {"slots_propuestos": [slot_real], "booking_match": 0})

    assert out1.get("booking") is not None
    assert out2.get("booking") is not None

    if out1.get("booking") and out2.get("booking"):
        assert out1["booking"]["evento_id"] == out2["booking"]["evento_id"]
