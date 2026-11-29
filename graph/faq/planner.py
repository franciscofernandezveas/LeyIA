"""graph/faq/planner.py — Decide qué hacer con la pregunta del usuario.

v2.6 — BUG FIX: substring "si" en el seguimiento de interés:
  - _SEGUIMIENTO_INTERES matcheaba por substring y "si" aparece dentro de
    "pensión", "visita", "análisis"... → el fast-path se disparaba sobre
    ~50% del tráfico real, ofreciendo agenda donde no correspondía.
    Descubierto por test/test_faq_followup.py (el test de familia pasaba
    por el fast-path, no por la decisión LLM).
  - El seguimiento corto ("ok", "dale", "si", "ya", "me interesa", ...)
    se compila como regex con bordes de palabra: (?<!\\w)...(?!\\w).
    Las frases multiword de _INTERES_PENDIENTE mantienen substring
    (son suficientemente específicas).
  - La política del planner queda intacta: degrade por ledger sin pisarlo,
    limpieza solo cuando el turno es una respuesta plana elegida por
    decisión propia.

v2.5 — CTA embebido de agenda + follow-up explícito:
  - Nueva acción responder_y_ofrecer_agenda: orienta el caso de familia
    primero y cierra con una invitación natural a agendar. No es el CTA
    standalone; es parte de la respuesta informativa.
  - Fast-path adicional de seguimiento: frases como "ok", "me interesa",
    "cuéntame más" sin oferta previa → responder_y_ofrecer_agenda.
  - El planner usa el ledger cta_agenda_ofrecida para no repetir ofertas:
    si ya se ofreció, degrada a responder_pregunta SIN pisar el ledger.

v2.4 — FIX "agendar forzado" (FAQ fast-path):
  - _AGENDAR_EXPLICITO deja de incluir "necesito un abogado" y "tomar mi
    caso"; esas frases las clasifica el padre como respuestas_faq y el
    FAQ debe orientar primero.
  - Guarda anti-negación: "no quiero agendar", "aún no quiero asesoría",
    etc. no disparan el CTA standalone.
  - Ejemplos normativos del LLM actualizados para reforzar que "necesito
    un abogado que tome mi caso" → responder_pregunta.
  - NOTA DE CONTRATO ajustada: la invitación a agendar como información
    (embebida) es distinta del CTA standalone, que solo viene del fast-path.

v2.3 — B4 (post-incidente producción 20/10): el CTA standalone de agenda
  deja de ser elegible por el LLM.

  Causal del bug: el LLM elegía sugerir_agendar ante descripciones de caso
  ("mi ex no me paga hace 8 meses", "¿cómo se demanda?") porque la
  definición de la acción ("que un abogado tome su caso") calzaba con el
  ~80% del tráfico real. El cliente recibía el CTA pelado — dos turnos
  seguidos — en vez de orientación.

  Ahora:
  - El catálogo del LLM tiene 4 acciones (responder_pregunta es default);
    sugerir_agendar NO existe para el LLM. La oferta de agenda vive
    embebida en la respuesta RAG (mission del faq_system_prompt v4.2.0).
  - sugerir_agendar subsiste en FAQDecision pero SOLO la emite el
    fast-path determinista (_AGENDAR_EXPLICITO: keywords reales).
  - La anti-repetición (CTA ×2) la resuelve el supervisor con el ledger
    cta_agenda_ofrecida (AgentState), no el planner — política de flujo
    vive en el router, idiom idéntico a intake_oferta_qid.
  - "quiero hablar con un abogado" pasa de _AGENDAR_EXPLICITO a
    _HUMANO_EXPLICITO: es pedir persona, no pedir hora (coherente con el
    clasificador padre).

v2.2 — FIX #7 (auditoría): fast-paths por substring.
  - Reordena: HUMANO → AGENDAR → SALUDO (con gate de largo). ...
  - Elimina _FUERA como fast-path. fuera_de_dominio queda al LLM.
  - SALUDO limitado a mensajes cortos (≤ 8 palabras).

v2.1 — Fast-paths ampliados: saludos, presentación y consultas generales.
"""
import logging
import re

from langchain_core.prompts import ChatPromptTemplate

from core.contracts import AgentState
from core.llm import with_structured_output

from .contracts import FAQDecision

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Fast-paths EXPLÍCITOS (0-LLM). Si no calza, el LLM decide.
# --------------------------------------------------------------------------
_SALUDO_PRESENTACION = (
    "hola", "buenas", "buenos dias", "buenas tardes", "buenas noches",
    "como me pueden ayudar", "como pueden ayudarme", "quienes son",
    "qué hacen", "que hacen", "a que se dedican", "a qué se dedican",
    "en que me pueden ayudar", "en qué me pueden ayudar", "servicios",
    "que servicios ofrecen", "qué servicios ofrecen", "donde quedan",
    "dónde quedan", "quienes son ustedes", "quiénes son ustedes",
    "presentacion", "presentación",
)

# v2.4: única vía al CTA standalone. Palabras de pedido EXPLÍCITO de
# hora/cita/asesoría. "necesito un abogado" / "tomar mi caso" FUERA:
# el clasificador padre las manda a respuestas_faq (orientar primero).
_AGENDAR_EXPLICITO = (
    "agendar", "reservar", "quiero una cita", "quiero asesoría",
    "quiero asesoria", "coordinar una cita", "coordinar una asesoría",
)

# v2.6: seguimiento corto con BORDES DE PALABRA. Substring aquí matcheaba
# "si" dentro de "pensión"/"visita" (bug en producción potencial) — la regex
# exige que la frase sea palabra completa.
_SEGUIMIENTO_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(p) for p in (
        "ok", "dale", "ya", "sí", "si", "me interesa",
        "cuéntame más", "cuentame mas", "como hago eso",
        "y eso como se hace", "como lo hago", "necesito ayuda",
    )) + r")(?!\w)",
    re.IGNORECASE,
)

# v2.5: frases multiword de interés pendiente — substring es seguro por
# especificidad ("me gustaría agendar" no aparece como substring casual).
_INTERES_PENDIENTE = (
    "me gustaría agendar", "me gustaria agendar",
    "podemos agendar", "quisiera agendar",
    "cuando tengan hora", "cuándo tengan hora",
    "me gustaría una asesoría", "me gustaria una asesoria",
)

_HUMANO_EXPLICITO = (
    "hablar con una ejecutiva", "hablar con una persona",
    "hablar con un humano", "persona real", "ejecutiva real",
    "llámame", "llamame", "contacto humano", "abogado real",
    "hablar directamente con alguien", "quiero una ejecutiva",
    "puedo hablar con alguien", "hablar con alguien de verdad",
    "quiero hablar con un abogado",   # v2.3: desde _AGENDAR_EXPLICITO
    # v2.4: rechazo explícito de la atención automatizada (coherente con la
    # sección ESCALAMIENTO HUMANO del faq_system_prompt v4.2.0).
    "eres un bot", "eres un robot", "eres una ia",
    "no quiero un bot", "no quiero hablar con una maquina",
    "no quiero hablar con una máquina", "no quiero atencion automatica",
    "no quiero atención automática",
)

# Patrones de negación inmediatamente anteriores a una keyword de agenda.
# Detectan "no quiero agendar", "aún no quiero asesoría", etc.
_NEGACION = (
    "no ", "no quiero ", "no voy a ", "no deseo ",
    "aún no ", "aun no ",
    "todavía no ", "todavia no ", "por ahora no ",
    "tampoco ", "nunca ",
)


def _negada(q: str, kw: str) -> bool:
    """Devuelve True si la keyword de agenda aparece precedida de negación
    en la ventana inmediata anterior (últimos 30 caracteres)."""
    i = q.find(kw)
    if i <= 0:
        return False
    ventana = q[max(0, i - 30):i].lower()
    return any(n in ventana for n in _NEGACION)


def _fast_path(query: str) -> FAQDecision | None:
    q = query.lower().strip().rstrip("?").rstrip("!")

    # HUMANO primero (v2.2): las keywords son específicas; sin gate de largo.
    if any(p in q for p in _HUMANO_EXPLICITO):
        return FAQDecision(accion="hablar_humano",
                           razon="solicitud explícita de contacto humano")

    # SEGUIMIENTO DE INTERÉS (v2.5, matching por palabra completa en v2.6):
    # convierte aceptaciones/seguimientos sin oferta previa en una oferta
    # embebida real, en vez de perder la conversión.
    if _SEGUIMIENTO_RE.search(q) or any(p in q for p in _INTERES_PENDIENTE):
        return FAQDecision(
            accion="responder_y_ofrecer_agenda",
            razon="seguimiento de interés; se orienta y se ofrece agenda (0-LLM)",
        )

    # AGENDAR (v2.2/2.4): única forma del CTA standalone, con guarda
    # anti-negación para no forzar la oferta cuando el cliente la rechaza.
    if any(p in q and not _negada(q, p) for p in _AGENDAR_EXPLICITO):
        return FAQDecision(accion="sugerir_agendar",
                           razon="solicitud explícita de agendamiento")

    # SALUDO al final y con gate de largo (v2.2).
    if len(q.split()) <= 8 and any(p in q for p in _SALUDO_PRESENTACION):
        return FAQDecision(accion="responder_pregunta",
                           razon="saludo, presentación o consulta general del estudio")

    return None


def _decidir_llm(state: AgentState) -> FAQDecision:
    history = "\n".join(
        f"- {m.type}: {m.content[:200]}"
        for m in state.get("messages", [])[-5:]
    ) or "(sin historial)"

    prompt_text = f"""Eres el planner del agente FAQ de Manzzo y Cía (Derecho de Familia, Chile).
Decide la mejor acción para ESTE mensaje del usuario.

Mensaje del usuario: {state['query']}

Historial reciente:
{history}

Acciones posibles (devuelve UNA):
- responder_pregunta: orientar con contenido (caso propio, proceso, costos,
  documentos, plazos, consecuencias). ACCIÓN DEFAULT y la más frecuente.
- responder_y_ofrecer_agenda: usar cuando la consulta es sobre un caso de
  familia (pensión, visitas, divorcio) y la respuesta informativa puede
  cerrarse con una invitación natural a agendar asesoría ("Si quiere, podemos
  agendar una hora con una abogada para revisar su caso en detalle").
  NO usar si ya ofreciste agenda en el turno anterior ni si el usuario
  rechazó agendar. NO usar en temas administrativos o saludos puros.
- sugerir_agendar: SOLO si el usuario pidió EXPLÍCITAMENTE hora/cita/
  asesoría. Esta acción es determinista y la controla el fast-path.
- hablar_humano: pide EXPLÍCITAMENTE hablar con persona/ejecutiva real o
  rechaza la atención automatizada.
- fuera_de_dominio: nada relacionado con servicios legales.
- pedir_clarificacion: SOLO si el mensaje es realmente incomprensible.

NOTA DE CONTRATO (v2.5):
- responder_y_ofrecer_agenda es la forma de convertir orientación en
  agendamiento sin ser invasivo. Responde primero, invita después.
- NO vuelvas a ofrecer agenda si el asistente ya lo hizo en el último
  mensaje (texto breve que termina en "¿Le interesa?" / "¿Cómo prefiere?").
- La aceptación implícita ("sí", "dale") sin oferta previa la gestiona el
  clasificador padre; tú responde la nueva consulta.

Ejemplos normativos:
- "mi ex no me paga la pensión hace 8 meses" → responder_y_ofrecer_agenda
- "¿cómo se hace para demandar? no sé de trámites" → responder_y_ofrecer_agenda
- "¿cuánto cobran por demandar pensión?" → responder_pregunta
- "me llegó demanda, ¿qué hago?" → responder_y_ofrecer_agenda
- "necesito un abogado que tome mi caso" → responder_y_ofrecer_agenda
- "quiero una cita" → sugerir_agendar
- "no quiero agendar, solo información" → responder_pregunta
- "quiero hablar con un abogado" → hablar_humano
- "eres un bot, pásame con alguien" → hablar_humano
- "¿me recomiendan un contador?" → fuera_de_dominio

Devuelve SOLO la acción y una justificación breve. No inventes hechos."""  # noqa: E501

    try:
        prompt = ChatPromptTemplate.from_messages([("system", prompt_text)])
        extractor = prompt | with_structured_output(FAQDecision)
        return extractor.invoke({})
    except Exception as e:
        logger.warning("[faq] planner LLM falló: %s", e)
        return FAQDecision(accion="responder_pregunta",
                           razon="fallback por error del planner")


def faq_planner(state: AgentState) -> AgentState:
    raw = state.get("query", "")
    decision = _fast_path(raw) or _decidir_llm(state)
    logger.info("[faq] acción=%s razon=%s", decision.accion,
                decision.razon)

    # Política anti-repetición del CTA (ledger one-shot por sesión):
    # - oferta (standalone o embebida) → ledger ON
    # - respuesta plana por decisión propia → ledger OFF (se podrá ofrecer
    #   de nuevo en turnos posteriores)
    # - oferta degradada porque ya se ofreció → NO tocar el ledger: sigue ON
    #   y el supervisor la seguirá bloqueando hasta una respuesta plana real.
    ya_ofrecido = bool(state.get("cta_agenda_ofrecida"))
    out: dict = {"faq_decision": decision.model_dump()}

    if decision.accion in ("sugerir_agendar", "responder_y_ofrecer_agenda"):
        if ya_ofrecido:
            decision.accion = "responder_pregunta"
            decision.razon = f"CTA ya ofrecido → degradado | {decision.razon}"
            out["faq_decision"] = decision.model_dump()
        else:
            out["cta_agenda_ofrecida"] = True
    elif decision.accion in ("responder_pregunta", "pedir_clarificacion"):
        out["cta_agenda_ofrecida"] = False

    return out
