"""graph/faq/builder.py — Subgrafo especializado FAQ.

v3.5 — Se conecta el nuevo nodo responder_y_ofrecer_agenda:
  - Añade el nodo al grafo.
  - El route_faq lo enruta como acción propia.
  - Termina en END como el resto de nodos FAQ.
"""

from langgraph.graph import END, START, StateGraph

from core.contracts import AgentState

from .nodes import (
    derivar_a_ejecutiva,
    derivar_a_fuera_dominio,
    pedir_clarificacion,
    responder_pregunta,
    responder_y_ofrecer_agenda,
    sugerir_agendar,
)
from .planner import faq_planner
from .supervisor import route_faq


def build_faq_graph():
    b = StateGraph(AgentState)

    # Planner: decide qué acción FAQ ejecutar.
    b.add_node("faq_planner", faq_planner)

    # Nodos de acción FAQ.
    b.add_node("responder_pregunta", responder_pregunta)
    b.add_node("responder_y_ofrecer_agenda", responder_y_ofrecer_agenda)
    b.add_node("pedir_clarificacion", pedir_clarificacion)
    b.add_node("sugerir_agendar", sugerir_agendar)
    b.add_node("derivar_a_ejecutiva", derivar_a_ejecutiva)
    b.add_node("derivar_a_fuera_dominio", derivar_a_fuera_dominio)

    b.add_edge(START, "faq_planner")

    # El planner emite faq_decision.accion; route_faq la mapea a nodo.
    b.add_conditional_edges("faq_planner", route_faq, {
        "responder_pregunta": "responder_pregunta",
        "responder_y_ofrecer_agenda": "responder_y_ofrecer_agenda",
        "pedir_clarificacion": "pedir_clarificacion",
        "sugerir_agendar": "sugerir_agendar",
        "derivar_a_ejecutiva": "derivar_a_ejecutiva",
        "derivar_a_fuera_dominio": "derivar_a_fuera_dominio",
    })

    # Todos los nodos terminales terminan en END.
    for terminal in (
        "responder_pregunta",
        "responder_y_ofrecer_agenda",
        "pedir_clarificacion",
        "sugerir_agendar",
        "derivar_a_ejecutiva",
        "derivar_a_fuera_dominio",
    ):
        b.add_edge(terminal, END)

    return b.compile()
