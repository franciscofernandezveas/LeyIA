"""test/test_faq_followup.py — Regresión del follow-up FAQ v2.5/v2.6/v3.5.

Cubre:
- planner: CTA embebido (responder_y_ofrecer_agenda) en casos de familia.
- planner: seguimiento de interés SIN falsos positivos por substring
  ("si" dentro de "pensión" no dispara — bug descubierto por esta suite).
- planner: anti-repetición del CTA y gestión del ledger.
- nodo responder_y_ofrecer_agenda: emite info + invitación + botón nativo
  (incluye fallback si falta la plantilla en prompts.yaml).
- supervisor route_faq: rutea la nueva acción y aplica one-shot.
- builder: el subgrafo FAQ compila con el nuevo nodo.
"""

import pytest
from langchain_core.messages import AIMessage  # noqa: F401  (tipo en asserts)
from langchain_core.runnables import RunnableLambda

import graph.faq.builder as faq_builder
import graph.faq.nodes as faq_nodes
import graph.faq.planner as faq_planner
from graph.faq.supervisor import route_faq


# ---------------------------------------------------------------------------
# Fixtures y helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def state_base():
    return {
        "thread_id": "wa-56900000001",
        "query": "",
        "messages": [],
        "category": "consulta_general",
        "sentiment": "neutro",
        "asistente_presentado": False,
        "cta_agenda_ofrecida": False,
    }


class _FakeLLM:
    """LLM fake: devuelve contenido fijo, sin llamar a OpenAI."""
    def __init__(self, content: str):
        self.content = content

    def invoke(self, *args, **kwargs):
        return type("R", (), {"content": self.content})()


def _cfg_minima(con_cta_embebido: bool = True) -> dict:
    atn = {
        "tonos": {"neutro": "neutro", "positivo": "positivo",
                  "negativo": "negativo"},
        "faq_system_prompt": ("Eres LeyIA. Contexto: {context} "
                              "Tono: {tono} {instruccion_apertura}"),
        "faq_error": "Tuvimos un problema: {wa_link}",
        "faq_clarificacion": "¿Puede aclarar su consulta?",
        "cta_agendar": "¿Quiere agendar una asesoría?",
        "fuera_dominio_message": "Eso queda fuera de nuestros servicios. {apertura}",
    }
    if con_cta_embebido:
        atn["cta_agendar_embebido"] = (
            "Si quiere, podemos agendar una asesoría con una abogada. "
            "¿Le gustaría ver horarios?"
        )
    return {"atencion": atn}


@pytest.fixture
def mock_faq_io(monkeypatch):
    """Aísla los nodos FAQ de RAG, LLM y config de prompts."""
    monkeypatch.setattr(faq_nodes, "retrieve", lambda q, k=3: [])
    monkeypatch.setattr(faq_nodes, "LLM",
                        _FakeLLM("Puede demandar por pensión de alimentos."))
    monkeypatch.setattr(faq_nodes, "_guardar_ai", lambda *a, **k: None)
    monkeypatch.setattr(faq_nodes, "_wa_link", lambda *a, **k: "https://wa.me/x")
    monkeypatch.setattr(faq_nodes, "_cfg", lambda: _cfg_minima())


@pytest.fixture
def mock_planner_llm(monkeypatch):
    """Fuerza la decisión del LLM del planner.

    Debe devolver un Runnable: el planner construye
    `prompt | with_structured_output(...)` y el operador | de
    ChatPromptTemplate exige Runnable/callable/dict al lado derecho. Una
    clase ad-hoc (type("C")) rompe el chain y el planner cae al fallback
    — eso fue justamente lo que este test descubrió.
    """
    from graph.faq.contracts import FAQDecision

    def _set(accion: str, razon: str = "sim"):
        monkeypatch.setattr(
            faq_planner, "with_structured_output",
            lambda _model: RunnableLambda(
                lambda _pv: FAQDecision(accion=accion, razon=razon)),
        )
    return _set


# ---------------------------------------------------------------------------
# Tests del planner — CTA embebido y ledger
# ---------------------------------------------------------------------------
def test_planner_familia_ofrece_agenda_embebida(state_base, mock_planner_llm):
    """v2.5: consulta de familia orienta Y ofrece agenda embebida."""
    mock_planner_llm("responder_y_ofrecer_agenda", "caso familia convertible")
    state = {**state_base,
             "query": "mi ex no me paga la pensión hace 8 meses",
             "category": "pension_alimentos"}
    out = faq_planner.faq_planner(state)
    assert out["faq_decision"]["accion"] == "responder_y_ofrecer_agenda"
    assert out["cta_agenda_ofrecida"] is True


def test_planner_no_repite_cta_si_ya_se_ofrecio(state_base, mock_planner_llm):
    """v2.5: si ya se ofreció agenda, la nueva oferta se degrada.
    La degradación NO pisa el ledger (sigue True en state); solo una
    respuesta plana elegida por decisión propia lo limpia."""
    mock_planner_llm("responder_y_ofrecer_agenda", "oferta potencial")
    state = {**state_base, "query": "y después qué hago",
             "category": "pension_alimentos", "cta_agenda_ofrecida": True}
    out = faq_planner.faq_planner(state)
    assert out["faq_decision"]["accion"] == "responder_pregunta"
    assert out.get("cta_agenda_ofrecida", True) is True


def test_planner_respuesta_sin_cta_limpia_ledger(state_base, mock_planner_llm):
    """v2.5: respuesta plana por decisión propia limpia el ledger."""
    mock_planner_llm("responder_pregunta", "respuesta plana")
    state = {**state_base, "query": "cuánto cuesta una demanda",
             "category": "pension_alimentos", "cta_agenda_ofrecida": True}
    out = faq_planner.faq_planner(state)
    assert out["faq_decision"]["accion"] == "responder_pregunta"
    assert out["cta_agenda_ofrecida"] is False


# ---------------------------------------------------------------------------
# Tests del planner — fast-paths (0-LLM) y bug de substring (v2.6)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("q", [
    "ok", "dale", "sí", "si", "me interesa", "necesito ayuda",
    "cuéntame más", "como hago eso",
    "me gustaría agendar", "podemos agendar", "quisiera agendar",
    "cuando tengan hora", "me gustaría una asesoría",
])
def test_planner_interes_dispara_agenda_embebida(state_base, q):
    """Frases de seguimiento/interés → CTA embebido, sin LLM."""
    state = {**state_base, "query": q, "category": "pension_alimentos"}
    out = faq_planner.faq_planner(state)
    assert out["faq_decision"]["accion"] == "responder_y_ofrecer_agenda", q
    assert out["cta_agenda_ofrecida"] is True


@pytest.mark.parametrize("q", [
    "mi ex no me paga la pensión hace 8 meses",   # "si" dentro de "pensión"
    "cómo funciona el régimen de visitas",        # "si" dentro de "visitas"
    "el tribunal me notificó la resolución",      # "ok"? no, "si"? no
    "es posible pedir una rebaja",                # "si" posible? "posible" no tiene "si"
])
def test_planner_no_falsos_positivos_por_substring(state_base,
                                                   mock_planner_llm, q):
    """v2.6: estas frases contienen tokens cortos como substring; el
    fast-path NO debe dispararse y la decisión queda al LLM (mockeado
    aquí como respuesta plana)."""
    mock_planner_llm("responder_pregunta", "decisión del LLM")
    state = {**state_base, "query": q, "category": "pension_alimentos"}
    out = faq_planner.faq_planner(state)
    assert out["faq_decision"]["accion"] == "responder_pregunta", q
    assert out["cta_agenda_ofrecida"] is False


def test_planner_agendar_explicito_sigue_siendo_standalone(state_base):
    """v2.4: 'agendar' explícito sigue siendo CTA standalone."""
    state = {**state_base, "query": "quiero agendar una asesoría",
             "category": "pension_alimentos"}
    out = faq_planner.faq_planner(state)
    assert out["faq_decision"]["accion"] == "sugerir_agendar"
    assert out["cta_agenda_ofrecida"] is True


def test_planner_negacion_no_ofrece_agenda(state_base):
    """v2.4/2.5: 'no quiero agendar' no dispara oferta."""
    state = {**state_base,
             "query": "no quiero agendar, solo información",
             "category": "pension_alimentos"}
    out = faq_planner.faq_planner(state)
    assert out["faq_decision"]["accion"] != "sugerir_agendar"


def test_planner_humano_explicito_derivacion(state_base):
    """v2.3: 'quiero hablar con un abogado' es humano, no agenda."""
    state = {**state_base, "query": "quiero hablar con un abogado",
             "category": "pension_alimentos"}
    out = faq_planner.faq_planner(state)
    assert out["faq_decision"]["accion"] == "hablar_humano"


# ---------------------------------------------------------------------------
# Tests del nodo responder_y_ofrecer_agenda
# ---------------------------------------------------------------------------
def test_responder_y_ofrecer_agenda_emite_cta(mock_faq_io):
    """v3.5: dos burbujas (info + invitación) y botón nativo de agendar."""
    state = {
        "thread_id": "wa-56900000001",
        "query": "mi ex no me paga hace 8 meses",
        "messages": [],
        "category": "pension_alimentos",
        "sentiment": "neutro",
        "asistente_presentado": False,
        "cta_agenda_ofrecida": False,
    }
    out = faq_nodes.responder_y_ofrecer_agenda(state)

    assert out["cta_agenda_ofrecida"] is True
    assert out["response_interactive"]["kind"] == "buttons"
    assert out["response_interactive"]["buttons"][0]["id"] == "agendar"
    assert out["response_interactive"]["buttons"][0]["title"] == "Agendar una hora"
    assert len(out["response_bubbles"]) == 2
    assert "agendar" in out["response_bubbles"][-1].lower()
    assert len(out["messages"]) == 1
    assert out["messages"][0].type == "ai"
    assert out["asistente_presentado"] is True


def test_responder_y_ofrecer_agenda_fallback_sin_config(monkeypatch):
    """v3.5 defensivo: sin cta_agendar_embebido en config, el fallback
    hardcodeado evita el crash."""
    monkeypatch.setattr(faq_nodes, "retrieve", lambda q, k=3: [])
    monkeypatch.setattr(faq_nodes, "LLM", _FakeLLM("Info simulada."))
    monkeypatch.setattr(faq_nodes, "_guardar_ai", lambda *a, **k: None)
    monkeypatch.setattr(faq_nodes, "_wa_link", lambda *a, **k: "https://wa.me/x")
    monkeypatch.setattr(faq_nodes, "_cfg",
                        lambda: _cfg_minima(con_cta_embebido=False))

    state = {
        "thread_id": "wa-56900000001",
        "query": "mi ex no me paga hace 8 meses",
        "messages": [],
        "category": "pension_alimentos",
        "sentiment": "neutro",
        "asistente_presentado": False,
    }
    out = faq_nodes.responder_y_ofrecer_agenda(state)

    assert len(out["response_bubbles"]) == 2
    assert "agendar" in out["response_bubbles"][-1].lower()
    assert out["response_interactive"]["buttons"][0]["id"] == "agendar"


# ---------------------------------------------------------------------------
# Tests del supervisor (router del subgrafo FAQ)
# ---------------------------------------------------------------------------
def test_route_faq_nueva_accion():
    st = {"faq_decision": {"accion": "responder_y_ofrecer_agenda"},
          "cta_agenda_ofrecida": False}
    assert route_faq(st) == "responder_y_ofrecer_agenda"


def test_route_faq_degrada_repeticion_embebida():
    st = {"faq_decision": {"accion": "responder_y_ofrecer_agenda"},
          "cta_agenda_ofrecida": True}
    assert route_faq(st) == "responder_pregunta"


def test_route_faq_degrada_repeticion_standalone():
    st = {"faq_decision": {"accion": "sugerir_agendar"},
          "cta_agenda_ofrecida": True}
    assert route_faq(st) == "responder_pregunta"


def test_route_faq_standalone_primera_vez():
    st = {"faq_decision": {"accion": "sugerir_agendar"},
          "cta_agenda_ofrecida": False}
    assert route_faq(st) == "sugerir_agendar"


def test_route_faq_humano_fuera_dominio_fallback():
    assert route_faq({"faq_decision": {"accion": "hablar_humano"}}) == \
        "derivar_a_ejecutiva"
    assert route_faq({"faq_decision": {"accion": "fuera_de_dominio"}}) == \
        "derivar_a_fuera_dominio"
    assert route_faq({"faq_decision": {"accion": "inventado"}}) == \
        "responder_pregunta"
    assert route_faq({}) == "responder_pregunta"


# ---------------------------------------------------------------------------
# Test del builder (compilación del subgrafo con el nuevo nodo)
# ---------------------------------------------------------------------------
def test_builder_compila_con_nuevo_nodo():
    """El subgrafo FAQ debe compilar sin ValueError con
    responder_y_ofrecer_agenda conectado al router."""
    grafo = faq_builder.build_faq_graph()
    assert grafo is not None
