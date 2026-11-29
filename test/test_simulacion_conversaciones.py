"""test/test_simulacion_conversaciones.py — Simulación E2E conversacional.

Ejecuta el pipeline real de nodos (receive_message → analyze_sentiment →
route_query → subgrafo) turno a turno, con LLM/BD/Calendar mockeados,
sobre escenarios reconstruidos de conversations_rows.csv.

Concluye el fix v23: invariante de identidad — jamás una descripción
jurídica ("Deudora De Pension") puede llegar a lead_nombre, leads,
escalaciones ni al nombre del email del estudio.
"""
from __future__ import annotations

import contextlib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

import graph.nodes as parent
import graph.faq.nodes as faq
import graph.booking.nodes as bk
import graph.intake.nodes as intake

from core.contracts import AnalisisResult


# ---------------------------------------------------------------------------
# Utilidades locales (espejo de _norm_simple, sin depender de su firma real)
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


# ---------------------------------------------------------------------------
# Config de prompts mínima
# ---------------------------------------------------------------------------
CFG_FAKE = {
    "classification": {
        "system_prompt": "Clasifica el último mensaje.",
        "few_shot_examples": [],
    },
    "atencion": {
        "tonos": {"neutro": "neutro", "positivo": "positivo",
                  "negativo": "negativo"},
        "faq_system_prompt": "SISTEMA FAQ\n{context}\n{tono}\n{instruccion_apertura}",
        "faq_error": "error {wa_link}",
        "faq_clarificacion": "¿me das más detalle?",
        "cta_agendar": "¿Quieres agendar una hora?",
        "fuera_dominio_message": "fd {apertura}",
        "hilo_cerrado_message": "seguimiento {whatsapp_ejecutiva} {thread_id}",
        "handoff_message": "derivado {apertura} {whatsapp_ejecutiva} {thread_id}",
        "summary_system_prompt": "Resume el caso en ficha.",
        "handoff_choice_message": "¿1 ficha o 2 directo? {apertura}",
        "handoff_choice_retry_message": "no entendí, ¿1 o 2? {apertura}",
        "agenda_inicio_aviso": "Aviso de privacidad.",
        "agenda_pedir_nombre": "¿Tu nombre completo?",
        "agenda_pedir_email": "¿Tu correo?",
        "agenda_pedir_modalidad": "¿1 Online o 2 Presencial?",
        "agenda_proponer_slots": "{nombre}, tengo estas horas:\n{opciones}",
        "agenda_reintento_slots": "Elige una opción:\n{opciones}",
        "agenda_eleccion_ambigua": "¿Cuál de estas?\n{opciones}",
        "agenda_slot_ocupado": "{nombre}, esa hora se ocupó:\n{opciones}",
        "agenda_confirmada": ("Confirmada {nombre} {fecha} {hora_inicio}-"
                              "{hora_fin} {modalidad_linea} {html_link}"),
        "agenda_sin_horarios": "sin horarios",
        "agenda_abortado": "agendamiento cancelado",
        "agenda_cancelada": "cita cancelada",
        "agenda_lateral_system": "lateral {opciones}",
    },
    "intake": {},
}


# ---------------------------------------------------------------------------
# Grabador de efectos laterales
# ---------------------------------------------------------------------------
@dataclass
class Recorder:
    conversations: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    leads: list = field(default_factory=list)
    escalations: list = field(default_factory=list)
    emails: list = field(default_factory=list)
    bookings: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Clasificador fake del padre
# ---------------------------------------------------------------------------
class ClasificadorFake:
    def __init__(self, script: list[str | None] | None = None):
        self.script = list(script or [])
        self.query_actual = ""
        self.categoria = "consulta_general"

    def __call__(self, _prompt_value) -> AnalisisResult:
        intent = self.script.pop(0) if self.script else None
        q = _norm(self.query_actual)
        if intent is None:
            if any(k in q for k in ("humano", "persona", "abogado", "ejecutiva")):
                intent = "hablar_humano"
            elif "agendar" in q or "hora" in q:
                intent = "agendar_asesoria"
            else:
                intent = "respuestas_faq"
        urgencia = "alta" if any(k in q for k in
                                 ("urgente", "detenid", "orden de arresto")) \
            else "media"
        return AnalisisResult(
            sentiment="neutro", urgency=urgencia, intent=intent,
            category=self.categoria, riesgo=False, reason="sim",
        )


_CLF = ClasificadorFake()


# ---------------------------------------------------------------------------
# Fixture "mundo"
# ---------------------------------------------------------------------------
@pytest.fixture
def mundo(monkeypatch):
    rec = Recorder()
    modulos = [parent, faq, bk, intake]

    def _patch_si_existe(nombre, fn):
        for m in modulos:
            if hasattr(m, nombre):
                monkeypatch.setattr(m, nombre, fn, raising=False)

    _patch_si_existe("_cfg", lambda: CFG_FAKE)
    _patch_si_existe("_guardar_ai", lambda *a, **k: None)
    _patch_si_existe("_upsert_conversacion_abierta", lambda tid: None)
    _patch_si_existe("_persist_escalation", lambda *a, **k: None)
    _patch_si_existe("_apertura_pres", lambda s: "")
    _patch_si_existe("_expirado", lambda ts, horas: False)
    _patch_si_existe("_telefono_cliente", lambda s: "56900000000")
    _patch_si_existe("_wa_link_cliente", lambda s: "https://wa.me/56900000000")
    _patch_si_existe("_wa_link", lambda *a, **k: "https://wa.me/56999999999")
    _patch_si_existe("_wa_link_display", lambda *a, **k: "https://wa.me/56999999999")
    _patch_si_existe("_wa_link_diagnostico", lambda *a, **k: "https://wa.me/56999999999")
    _patch_si_existe("_ejecutiva_number", lambda: "56999999999")
    _patch_si_existe("_evento_intake", lambda *a, **k: None)
    _patch_si_existe("_pack",
                     lambda burbujas, interactive=None: {
                         "response": "\n\n".join(burbujas),
                         "response_bubbles": list(burbujas),
                         "response_interactive": interactive})
    _patch_si_existe("_ficha_intake", lambda s: "")
    _patch_si_existe("_transcript_resumen", lambda s: "")

    monkeypatch.setattr(parent, "get_active_conversation_id",
                        lambda tid: "ses-sim")
    monkeypatch.setattr(parent, "insert_message",
                        lambda **kw: rec.messages.append(kw))
    monkeypatch.setattr(parent, "upsert_conversation",
                        lambda **kw: rec.conversations.append(kw))
    monkeypatch.setattr(parent, "upsert_lead",
                        lambda **kw: rec.leads.append(kw) or True)
    monkeypatch.setattr(parent, "insert_escalation",
                        lambda **kw: rec.escalations.append(kw) or True)
    monkeypatch.setattr(parent, "notificar_email",
                        lambda subject, body_html, **kw:
                        rec.emails.append({"subject": subject,
                                           "body": body_html}) or True)
    for m in (intake, bk):
        if hasattr(m, "upsert_lead"):
            monkeypatch.setattr(m, "upsert_lead",
                                lambda **kw: rec.leads.append(kw) or True)
    if hasattr(intake, "upsert_conversation"):
        monkeypatch.setattr(intake, "upsert_conversation",
                            lambda **kw: rec.conversations.append(kw))
    if hasattr(bk, "insert_escalation"):
        monkeypatch.setattr(bk, "insert_escalation",
                            lambda **kw: rec.escalations.append(kw) or True)

    fake_faq_llm = RunnableLambda(
        lambda pv: AIMessage(content="[FAQ] Respuesta simulada sobre tu consulta."))
    monkeypatch.setattr(faq, "retrieve", lambda q, k=3: [])
    monkeypatch.setattr(faq, "LLM", fake_faq_llm)
    monkeypatch.setattr(parent, "LLM", RunnableLambda(
        lambda pv: AIMessage(content="Resumen simulado del caso.")))

    from tools.google_calendar import TZ as GCAL_TZ, EventoAsesoria
    base = (datetime.now(GCAL_TZ) + timedelta(days=1)).replace(
        minute=0, second=0, microsecond=0)
    slots = [base.replace(hour=h) for h in (9, 11, 15, 17)]
    monkeypatch.setattr(bk, "horarios_disponibles", lambda _d: slots)
    monkeypatch.setattr(bk, "REQUIERE_APROBACION_AGENDAMIENTO", False)
    conn = MagicMock()
    monkeypatch.setattr(bk, "booking_confirmation",
                        lambda tid: contextlib.nullcontext(conn))
    monkeypatch.setattr(bk, "get_booking_for_confirmation", lambda *a: None)
    monkeypatch.setattr(bk, "get_last_booking_id", lambda *a: None)
    monkeypatch.setattr(bk, "consultar_evento_asesoria", lambda *a, **k: None)
    evento = EventoAsesoria(evento_id="evt-sim", html_link="https://cal/sim",
                            meet_link="https://meet.sim/abc",
                            fecha="12/11/2026", hora_inicio="09:00",
                            hora_fin="09:30", modalidad_label="Online")
    monkeypatch.setattr(bk, "crear_evento_asesoria", lambda *a, **k: evento)
    monkeypatch.setattr(bk, "reagendar_evento", lambda *a, **k: evento)
    monkeypatch.setattr(bk, "persist_booking",
                        lambda c, t, p: rec.bookings.append(p) or 1)
    monkeypatch.setattr(bk, "mark_booking_conversion", lambda *a: None)
    monkeypatch.setattr(bk, "cancelar_bookings_duplicados", lambda *a: 0)
    monkeypatch.setattr(bk, "notify_persisted_booking", lambda *a: None)

    return rec


@pytest.fixture(autouse=True)
def _clasificador_en_padre(monkeypatch):
    global _CLF
    _CLF = ClasificadorFake()
    monkeypatch.setattr(
        parent, "with_structured_output",
        lambda _model: RunnableLambda(lambda _pv: _CLF(_pv)))


def set_clf(script: list[str | None], categoria: str = "consulta_general"):
    _CLF.script = list(script)
    _CLF.categoria = categoria
    return _CLF


# ---------------------------------------------------------------------------
# Harness conversacional
# ---------------------------------------------------------------------------
@dataclass
class Sim:
    rec: Recorder
    thread_id: str = "wa-56900000001"
    state: dict = field(default_factory=dict)
    _intake_decision_inyectada: dict | None = None

    def __post_init__(self):
        self.state = {
            "thread_id": self.thread_id, "query": "", "messages": [],
            "session_id": None, "route": None, "closed": False,
            "intake_respuestas": {}, "intake_skipped": set(),
            "contacto": {}, "handoff_choice_attempts": 0,
            "booking_match_candidatos": [], "slots_propuestos": [],
        }

    def say(self, texto: str) -> dict:
        decision = self._intake_decision_inyectada
        self._intake_decision_inyectada = None
        self.state["messages"] = [*self.state["messages"],
                                  HumanMessage(content=texto)]
        _CLF.query_actual = texto
        self.state.update(parent.receive_message(self.state))
        self.state.update(parent.analyze_sentiment(self.state))
        self._dispatch(decision=decision)
        return self.state

    def inyectar_decision_intake(self, decision: dict) -> None:
        """Simula la decisión del planner del intake para el próximo turno.
        Útil para flujos E2E donde no corremos el LLM del planner real."""
        self._intake_decision_inyectada = decision

    def _dispatch(self, decision: dict | None = None):
        ruta = parent.route_query(self.state)
        if ruta == parent.ROUTE_FAQ:
            self.state.update(faq.responder_pregunta(self.state))
            self._salida_faq()
        elif ruta == parent.ROUTE_FUERA_DOMINIO:
            self.state.update(faq.derivar_a_fuera_dominio(self.state))
        elif ruta == parent.ROUTE_HANDOFF_CHOICE:
            self.state.update(parent.preguntar_preferencia_handoff(self.state))
        elif ruta == parent.ROUTE_HANDOFF:
            self.state.update(parent.handoff_humano(self.state))
        elif ruta == parent.ROUTE_AGENDAR:
            self._booking_step()
        elif ruta == parent.ROUTE_INTAKE:
            self._intake_step(decision=decision)

    def _salida_faq(self):
        nxt = parent.route_post_faq(self.state)
        if nxt == parent.ROUTE_HANDOFF_CHOICE:
            self.state.update(parent.preguntar_preferencia_handoff(self.state))
        elif nxt == parent.ROUTE_INTAKE:
            self._intake_step()
        elif nxt == parent.ROUTE_HANDOFF:
            self.state.update(parent.handoff_humano(self.state))

    def _booking_step(self):
        stage = self.state.get("booking_stage")
        if not stage:
            if parent._contacto_confiable(self.state):
                self.state.update(bk.pedir_email(self.state))
            else:
                self.state.update(bk.pedir_nombre(self.state))
            return
        if stage.startswith("captura_"):
            decision = {}
            if stage == "captura_nombre":
                n = parent._extraer_nombre(self.state.get("query", "") or "")
                if n:
                    decision["nombre"] = n
            self.state.update(bk.procesar_captura(
                {**self.state, "booking_decision": decision or {}}))
            return
        if stage == "propuesta":
            self.state.update(bk.confirmar_y_crear(
                {**self.state, "booking_match": 0}))

    def _intake_step(self, decision: dict | None = None):
        if not self.state.get("intake_activo"):
            self.state.update(intake.iniciar_ficha(self.state))
        elif self.state.get("intake_exit") == "pausa" \
                or self.state.get("intake_resume"):
            self.state.update(intake.reanudar(self.state))
        else:
            self.state.update(intake.procesar_respuesta(
                {**self.state, "intake_decision": decision or None}))
        nxt = parent.route_post_intake(self.state)
        if nxt == parent.ROUTE_HANDOFF:
            self.state.update(parent.handoff_humano(self.state))
        elif nxt == parent.ROUTE_FAQ:
            self.state.update(faq.responder_pregunta(self.state))
            self._salida_faq()


# ---------------------------------------------------------------------------
# INVARIANTE DE IDENTIDAD
# ---------------------------------------------------------------------------
_TOKENS_PROHIBIDOS = {
    "deudor", "deudora", "pension", "papa", "mama", "imputado", "imputada",
    "victima", "independiente", "cesante", "consulta", "atencion",
}

_NOMBRE_BODY_RE = re.compile(r"<b>Nombre:</b>\s*(.*?)\s*</p>")
_SUBJECT_NOMBRE_RE = re.compile(r"Nuevo lead:\s*(.*?)\s*\|")


def _nombres_expuestos(rec: Recorder, state: dict | None = None) -> list[str]:
    out = []
    if state is not None:
        out.append(state.get("lead_nombre"))
        out.append((state.get("intake_respuestas") or {}).get("nombre"))
    for lead in rec.leads:
        out.append((lead.get("intake_respuestas") or {}).get("nombre"))
    for e in rec.emails:
        if m := _SUBJECT_NOMBRE_RE.search(e["subject"]):
            out.append(m.group(1))
        if m := _NOMBRE_BODY_RE.search(e["body"]):
            out.append(m.group(1))
    for b in rec.bookings:
        out.append(b.get("cliente_nombre"))
    return out


def assert_identidad_limpia(rec: Recorder, state: dict | None = None):
    for n in filter(None, _nombres_expuestos(rec, state)):
        tokens = set(_norm(str(n)).replace("_", " ").split())
        sucios = tokens & _TOKENS_PROHIBIDOS
        assert not sucios, f"identidad contaminada: {n!r} (tokens: {sucios})"


# ---------------------------------------------------------------------------
# ESCENARIOS
# ---------------------------------------------------------------------------

class TestS1_FunnelFaqBookingFeliz:
    def test_flujo_completo(self, mundo):
        set_clf(["respuestas_faq", "agendar_asesoria"],
                categoria="pension_alimentos")
        sim = Sim(rec=mundo)

        st = sim.say("hola, necesito ayuda con una deuda de pensión")
        assert st["asistente_presentado"] is True
        assert "[FAQ]" in st["response"]

        st = sim.say("quiero agendar una hora")
        assert "nombre" in _norm(st["response"])
        assert st["booking_stage"] == "captura_nombre"

        st = sim.say("Soy Claudio Martínez")
        assert st["lead_nombre"] == "Claudio Martínez"

        st = sim.say("martinezandresh9@gmail.com")
        assert st["lead_email"] == "martinezandresh9@gmail.com"

        st = sim.say("1")
        assert st["lead_modalidad"] == "online"
        assert st["booking_stage"] == "propuesta"

        st = sim.say("la primera")
        assert len(mundo.bookings) == 1
        assert mundo.bookings[0]["cliente_nombre"] == "Claudio Martínez"
        assert st["closed"] is False
        assert st["booking_stage"] is None
        assert_identidad_limpia(mundo, st)


class TestS2_SoyDeudora_IntakeCompleto:
    def test_hilo_completo(self, mundo):
        set_clf(["respuestas_faq", "hablar_humano"],
                categoria="pension_alimentos")
        sim = Sim(rec=mundo)

        st = sim.say("Hola, soy deudora de la pensión de alimentos, "
                     "me demandaron hace años")
        assert "nombre" not in (st.get("intake_respuestas") or {})
        assert not st.get("lead_nombre")

        st = sim.say("quiero hablar con una persona")
        assert st.get("handoff_choice_pending") is True

        st = sim.say("1")
        assert st.get("intake_activo") is True
        assert "autorizaci" in _norm(st["response"])

        st = sim.say("sí, autorizo")
        st = sim.say("Graciela Del Pilar Toledo Vivar")
        assert st["intake_respuestas"]["nombre"] == \
            "Graciela Del Pilar Toledo Vivar"

        st = sim.say("pilar.toledo.vivar1@gmail.com")
        assert st["intake_respuestas"]["email"] == \
            "pilar.toledo.vivar1@gmail.com"

        st = sim.say("Me demandaron por la pensión de alimentos de mi hijo "
                     "en 2013, no recuerdo bien la fecha")
        assert "situacion_actual" in st["intake_respuestas"]

        # El planner real del intake extraería el área del toque de lista.
        # Como el harness no lo simula, inyectamos la decisión para que
        # el flujo E2E avance; la validación del área queda en tests unitarios.
        sim.inyectar_decision_intake({"area_caso": "pensión de alimentos"})
        st = sim.say("Pensión de alimentos")
        assert st["intake_respuestas"]["area_caso"] == "pensión de alimentos"

        st = sim.say("me demandaron")
        assert st["intake_respuestas"]["etapa_proceso"] == \
            "me demandaron o me notificaron"

        st = sim.say("un hijo, mayor de edad")
        st = sim.say("soy cesante")
        assert st["intake_respuestas"]["nombre"] == \
            "Graciela Del Pilar Toledo Vivar"
        assert st["intake_respuestas"]["ingresos_rango"] == \
            "cesante o ingresos muy reducidos"

        st = sim.say("ninguna")
        st = sim.say("Santiago")
        assert st["intake_completado"] is True

        assert mundo.escalations
        assert mundo.escalations[-1]["motivo"] == "hablar_abogada"
        assert "Graciela Del Pilar Toledo Vivar" in mundo.emails[-1]["subject"]
        assert_identidad_limpia(mundo, st)


class TestS3_UrgenciaApremio:
    def test_flujo(self, mundo):
        set_clf(["hablar_humano"], categoria="pension_alimentos")
        sim = Sim(rec=mundo)

        st = sim.say("tengo orden de arresto por la pensión de alimentos, "
                     "necesito hablar con un abogado urgente")
        assert st.get("handoff_choice_pending") is True
        assert st["urgency"] == "alta"

        st = sim.say("2")
        assert mundo.escalations[-1]["motivo"] == "contacto_directo"
        assert st["closed"] is True
        assert_identidad_limpia(mundo, st)

    def test_detector_urgencia(self):
        assert intake._es_urgencia(
            {"query": "tengo orden de arresto por la pensión"}, {}) is True
        assert intake._es_urgencia(
            {"query": ""},
            {"medidas_apremio": "no tengo orden de arresto"}) is False


class TestS4_PenalSoyImputado:
    def test_flujo(self, mundo):
        set_clf(["hablar_humano"])
        sim = Sim(rec=mundo)

        st = sim.say("Soy Juan Espinoza, me detuvieron anoche y me quitaron "
                     "el auto")
        resp = st.get("intake_respuestas") or {}
        assert resp.get("nombre") == "Juan Espinoza"

        st = sim.say("soy imputado, quiero hablar con un abogado")
        resp = st.get("intake_respuestas") or {}
        assert resp.get("nombre") == "Juan Espinoza"

        st = sim.say("2")
        assert "Juan Espinoza" in mundo.emails[-1]["subject"]
        tokens_subject = set(_norm(mundo.emails[-1]["subject"]).split())
        assert "imputado" not in tokens_subject
        assert_identidad_limpia(mundo, st)

    def test_detector_detencion(self):
        assert intake._es_urgencia(
            {"query": "me detuvieron anoche"}, {}) is True


class TestS5_HumanoExplicitoHiloCerrado:
    def test_flujo(self, mundo):
        set_clf([])
        sim = Sim(rec=mundo)
        sim.state["closed"] = True

        st = sim.say("quiero hablar con una persona real")
        assert st["closed"] is False
        assert st.get("handoff_choice_pending") is True

        st = sim.say("2")
        assert mundo.escalations[-1]["motivo"] == "contacto_directo"
        assert st["closed"] is True
        assert_identidad_limpia(mundo, st)


class TestS6_HumanoDentroDeBooking:
    def test_flujo(self, mundo):
        set_clf(["agendar_asesoria", "hablar_humano"])
        sim = Sim(rec=mundo)

        sim.say("quiero agendar")
        sim.say("Soy Cristian Arancibia")
        sim.say("casmetal@gmail.com")
        st = sim.say("1")
        assert st["booking_stage"] == "propuesta"

        st = sim.say("mejor quiero hablar con una persona real")
        assert st["booking_stage"] is None
        assert st.get("handoff_choice_pending") is True

        st = sim.say("2")
        assert mundo.escalations[-1]["motivo"] == "contacto_directo"
        assert "Cristian Arancibia" in mundo.emails[-1]["subject"]
        assert_identidad_limpia(mundo, st)


class TestS7_AceptacionAmbigua:
    def test_si_suelto_va_a_faq(self, mundo):
        set_clf(["respuestas_faq", "agendar_asesoria"])
        sim = Sim(rec=mundo)
        sim.say("hola")
        st = sim.say("si")
        assert st["route"] == parent.ROUTE_FAQ
        assert st.get("booking_stage") is None
        assert_identidad_limpia(mundo, st)


class TestS8_PingPasivoNoReabre:
    def test_faq_en_cerrado_sigue_cerrado(self, mundo):
        set_clf(["respuestas_faq"])
        sim = Sim(rec=mundo)
        sim.state["closed"] = True
        st = sim.say("hola de nuevo, solo una duda")
        assert st["closed"] is True
        assert not mundo.escalations
        assert_identidad_limpia(mundo, st)


@pytest.mark.parametrize("frase", [
    "soy deudor de pensión",
    "soy papá de un niño de 5 años",
    "soy independiente, hago boletas",
    "soy cesante desde marzo",
    "soy imputado en una causa penal",
    "soy víctima de violencia intrafamiliar",
    "me llamo para una consulta",
    "soy de Puerto Montt",
])
def test_matriz_soy_adjetivo_no_contamina_estado(mundo, frase):
    set_clf(["respuestas_faq"])
    sim = Sim(rec=mundo)
    st = sim.say(frase)
    assert not st.get("lead_nombre")
    assert "nombre" not in (st.get("intake_respuestas") or {})
    assert_identidad_limpia(mundo, st)
