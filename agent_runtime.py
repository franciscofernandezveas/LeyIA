"""
agent_runtime.py - Helpers compartidos para invocar el grafo de LeyIA.

Este módulo extrae la lógica común que usan:
  - api.py (chat web con SSE + HITL)
  - integrations/whatsapp/handler.py (procesamiento de mensajes WhatsApp)

Evita duplicar pending_interrupts, state_values, invoke_sync, etc.
"""

import asyncio
import logging

from langchain_core.messages import AIMessage

from core.contracts import make_config
from graph.builder import agent_graph

logger = logging.getLogger("leyia-agent-runtime")

AGENT_AVAILABLE = agent_graph is not None


async def in_executor(func, *args):
    """Ejecuta una función síncrona en el thread pool por defecto."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: func(*args))


def graph_config(thread_id: str, user_id: str = "anon", channel: str = "api") -> dict:
    """
    Construye la config que recibe agent_graph.invoke/astream.

    Args:
        thread_id: id del hilo del checkpointer (determinístico por canal).
        user_id: identificador del usuario/cliente.
        channel: "api" para el chat web, "whatsapp" para WhatsApp.
    """
    config = dict(make_config(thread_id) or {})
    config["tags"] = ["leyia", channel, f"thread:{thread_id}"]
    config["metadata"] = {
        "thread_id": thread_id,
        "user_id": user_id,
        "channel": channel,
        "service": "leyia-api",
    }
    return config


def pending_interrupts(config: dict) -> list:
    """Interrupts pendientes del checkpoint (igual que en api.py)."""
    try:
        snap = agent_graph.get_state(config)
    except Exception as e:
        logger.warning(f"get_state falló: {e}")
        return []
    if not snap or not snap.tasks:
        return []
    return [i for task in snap.tasks for i in (task.interrupts or [])]


def state_values(config: dict) -> dict:
    """Valores del estado del grafo en el checkpoint actual."""
    try:
        snap = agent_graph.get_state(config)
        return (snap.values or {}) if snap else {}
    except Exception as e:
        logger.warning(f"get_state values falló: {e}")
        return {}


def _message_id(message):
    if isinstance(message, dict):
        return message.get("id")
    return getattr(message, "id", None)


def append_followup_message(
    config: dict,
    followup_id: str,
    body: str,
    provider_message_id: str,
    kind: str,
    attempt: int,
    sent_at,
) -> bool:
    """Agrega al checkpoint un follow-up ya enviado."""
    snapshot = agent_graph.get_state(config)
    values = (snapshot.values or {}) if snapshot else {}

    for message in values.get("messages") or []:
        if _message_id(message) == provider_message_id:
            return False

    message = AIMessage(
        content=body,
        id=provider_message_id,
        additional_kwargs={
            "origin": "whatsapp_followup",
            "followup_id": followup_id,
            "kind": kind,
            "attempt": attempt,
            "provider_message_id": provider_message_id,
            "sent_at": sent_at.isoformat(),
        },
    )

    agent_graph.update_state(config, {"messages": [message]})
    return True


def invoke_sync(payload: dict, config: dict):
    """Invocación síncrona del grafo (fallback cuando no hay astream)."""
    return agent_graph.invoke(payload, config=config)