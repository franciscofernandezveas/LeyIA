from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

import agent_runtime


class BookingState(MessagesState):
    session_id: str
    route: str
    booking_stage: str
    response: str


def test_followup_projection_preserves_pending_booking(monkeypatch):
    def confirm_booking(state: BookingState):
        decision = interrupt("¿Confirmas la reserva?")
        return {"booking_stage": "confirmed" if decision == "sí" else "cancelled"}

    builder = StateGraph(BookingState)
    builder.add_node("confirm_booking", confirm_booking)
    builder.add_edge(START, "confirm_booking")
    graph = builder.compile(checkpointer=InMemorySaver())
    monkeypatch.setattr(agent_runtime, "agent_graph", graph)

    def new_config():
        return agent_runtime.graph_config(
            "wa-test-followup",
            user_id="test-followup",
            channel="whatsapp",
        )

    initial_state = {
        "session_id": "booking-session",
        "route": "booking",
        "booking_stage": "awaiting_confirmation",
        "response": "¿Confirmas la reserva?",
    }
    graph.invoke(
        {
            **initial_state,
            "messages": [HumanMessage(content="Quiero reservar", id="inbound-1")],
        },
        config=new_config(),
    )
    pending_before = agent_runtime.pending_interrupts(new_config())
    assert len(pending_before) == 1, "El grafo debe quedar pausado antes de la prueba"

    body = "¿Aún te interesa confirmar tu reserva?"
    provider_id = "wamid.followup-test"
    sent_at = datetime(2026, 12, 2, 22, 21, 23, tzinfo=timezone.utc)
    args = ("followup-1", body, provider_id, "generic", 1, sent_at)

    assert agent_runtime.append_followup_message(new_config(), *args) is True
    assert agent_runtime.append_followup_message(new_config(), *args) is False

    saved_state = agent_runtime.state_values(new_config())
    projected = [message for message in saved_state["messages"] if message.id == provider_id]
    assert len(projected) == 1
    assert isinstance(projected[0], AIMessage)
    assert projected[0].content == body
    assert projected[0].additional_kwargs["sent_at"] == sent_at.isoformat()

    for key, value in initial_state.items():
        assert saved_state[key] == value, f"La proyección cambió {key}"

    pending_after = agent_runtime.pending_interrupts(new_config())
    assert pending_after == pending_before, (
        "La proyección debe conservar el mismo interrupt de confirmación"
    )

    resumed = graph.invoke(
        Command(resume={pending_before[0].id: "sí"}),
        config=new_config(),
    )
    assert resumed["booking_stage"] == "confirmed"
    assert resumed["session_id"] == initial_state["session_id"]
    assert agent_runtime.pending_interrupts(new_config()) == []
    assert sum(message.id == provider_id for message in resumed["messages"]) == 1