"""graph/booking/nodes.py — Acciones del sub-agente BOOKING.

v8.14 — Política de anticipación y aviso de agenda:
  - Las búsquedas y la regeneración de slots respetan el mínimo de Calendar.
  - El pedido para hoy muestra la política una vez antes de las alternativas.

v8.13 — Procedencia de identidad (coherente con graph/nodes.py v23):
  El skip del paso de nombre ya NO se decide por la mera presencia de
  lead_nombre: un nombre contaminado heredado ("Deudor De Pension") hacía
  que el wizard se saltara la pregunta y saludara con la descripción del
  caso. Ahora:
  - El skip solo procede si el nombre viene de la ficha de intake (ya
    validada por _v_nombre) o es _contacto_confiable() del padre
    (origen wizard_directo / mi_nombre_es / confirmado).
  - _v_nombre suma la capa compartida _candidato_es_nombre (filtro por
    TOKENS completos del padre: "Rosa Mamani" pasa, "Deudora De Pension"
    rechaza). Se mantiene _KW_NO_NOMBRE como estaba: matching por
    substring rechazaría apellidos reales (p.ej. "mama" ⊂ "Mamani").
  - procesar_captura marca contacto["nombre_origen"]="wizard_directo":
    la procedencia atraviesa sesiones y un nombre capturado por el wizard
    autoriza el skip en conversaciones futuras.
  - El import del padre es defensivo: si apareciera un ciclo de imports,
    se degrada a la política conservadora (nunca omitir la pregunta) en
    vez de romper el boot del grafo.

v8.12 — Fix F (paso 1): validadores semánticos de nombre/email:
  - _v_nombre rechaza frases que no son nombres propios ("Me Interesa",
    "Deudora De Pensión De") antes de la capa sintáctica.
  - _v_email sugiere el dominio probable ante typos (gmil.com → gmail.com)
    y exige confirmación en lugar de autocorregir.

v8.11 — Fix E: cancelación de citas + limpieza de duplicados heredados:
  - Nuevo nodo `cancelar_cita` expone `cancel_booking()` al grafo.
  - `confirmar_y_crear` limpia bookings duplicados heredados tras confirmar.
  - Si la cancelación deja al cliente sin citas, la conversación vuelve a
    status='open' (Opción 1 recomendada).

v8.10 — Fix compensación transaccional:
  - confirmar_y_crear cancela eventos de Calendar creados desde cero si
    persist_booking falla dentro de booking_confirmation.
  - No se compensan reagendamientos, porque ahí ya existía una reserva válida
    del cliente.

v8.9 — Fix notificaciones internas sin teléfono:
  - confirmar_y_crear incluye `cliente_telefono` en el payload del booking.
    Antes la clave no existía → `_send_booking_email()` recibía None y la
    plantilla no renderizaba la fila Teléfono; el WhatsApp interno tampoco
    lo mostraba. `_telefono_cliente(state)` deriva el número del thread_id
    de WhatsApp (mismo origen que el camino HITL rechazado).

v8.8 — Fix saludos reiterados:
  - responder_lateral incluye historial y la plantilla prohíbe saludar.
  - Todos los nodos que emiten burbujas levantan `asistente_presentado=True`
    para que el FAQ y otros sub-agentes sepan que la identidad ya fue
    anunciada.

v8.5 — UX horarios: cuando hay interactive nativo (buttons/lista), el mensaje
       de texto solo muestra la introducción; la lista numerada ya no se
       duplica en el cuerpo. Los horarios se leen exclusivamente desde los
       botones/lista nativos de WhatsApp.
v8.4 — Cierres exhaustivos: todos los retornos finales (éxito, HITL
       rechazado, fallo técnico, sin horarios, abortado) usan RESET_BOOKING.
v8.3 — Fix aviso de privacidad repetido.
v8.2 — FIX import constantes de booking.
v8.1 — Limpieza: se elimina `_slot_desde_raw`.
v8 — Interactivos reales en WhatsApp.
"""

import difflib
import logging
import unicodedata
from datetime import datetime, time, timedelta
from hashlib import sha256

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.errors import GraphInterrupt

from core.contracts import AgentState, EMAIL_RE, HitlPayload, TipoHITL
from core.db_client import (
    _get_engine,
    booking_confirmation,
    cancel_booking,
    cancelar_bookings_duplicados,
    get_booking_for_confirmation,
    get_last_booking_id,
    insert_escalation,
    mark_booking_conversion,
    notify_persisted_booking,
    persist_booking,
    upsert_lead,
)
from core.threads import normalize_thread_id
from core.llm import LLM
from graph.utils import (
    RESET_BOOKING,
    _cfg, _guardar_ai, _parse_dt, _primer_nombre, _recent_messages, _telefono_cliente,
)
from tools.google_calendar import (
    DIRECCION_OFICINA,
    EventoAsesoria,
    LeadCalendar,
    TZ as GCAL_TZ,
    cancelar_evento,
    consultar_evento_asesoria,
    crear_evento_asesoria,
    horarios_disponibles,
    primer_dia_agendable,  # Calendar v6.1
    reagendar_evento,
)

from .contracts import (
    AGENDA_DIAS_POR_TANDA, AGENDA_HORAS_POR_DIA, AGENDA_SLOTS_VENTANA_DIAS,
    AGENDA_VENTANA_MAX_DIAS, FRANJA_HORAS, REQUIERE_APROBACION_AGENDAMIENTO,
)

# v8.13 — capa de identidad compartida con el padre (graph/nodes.py v23).
# Import defensivo: si alguna vez aparece un ciclo de imports, se degrada
# a None y booking actúa con la política conservadora (nunca omitir la
# pregunta del nombre; validación solo con las capas de v8.12).
try:
    from graph.nodes import _candidato_es_nombre, _contacto_confiable
except ImportError:  # pragma: no cover — protección de boot
    _candidato_es_nombre = None
    _contacto_confiable = None


logger = logging.getLogger(__name__)

_DIASEM = ("lunes", "martes", "miércoles", "jueves",
           "viernes", "sábado", "domingo")
_DIAS_ABR = ("Lun", "Mar", "Mie", "Jue", "Vie", "Sab", "Dom")

# Botones nativos de modalidad.
_BOTONES_MODALIDAD = {"kind": "buttons",
                      "buttons": [{"id": "online", "title": "Online"},
                                  {"id": "presencial", "title": "Presencial"}]}

# Etiquetas humanas para el ack de precarga.
_PRECARGA_LABELS = {"lead_nombre": "su nombre", "lead_email": "su correo"}


# ---------------------------------------------------------------------------
# Utilidades de normalización
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    s = (s or "").strip()
    return "".join(c for c in unicodedata.normalize("NFD", s.lower())
                   if unicodedata.category(c) != "Mn")


# Frases que jamás son un nombre propio (normalizadas con _norm).
_FRASES_NO_NOMBRE = frozenset(
    _norm(x) for x in (
        "me interesa", "si", "sí", "ok", "dale", "ya", "bueno", "listo",
        "perfecto", "gracias", "buenas tardes", "hola", "no gracias",
    )
)

# Keywords que delatan que el cliente describió su caso en vez de su nombre
# (todas en forma normalizada, sin tildes). Se mantiene matching por
# substring tal como v8.12: agregar aquí palabras de un token ("mama",
# "papa") rechazaría apellidos reales que las contienen ("Rosa Mamani");
# ese nivel de precisión lo aporta _candidato_es_nombre (tokens completos).
_KW_NO_NOMBRE = (
    "pension", "deudor", "deudora", "demanda", "consulta",
    "abogad", "embargo", "apremio", "divorcio", "causa",
    "necesito", "quiero", "ayuda", "hijo", "hija", "alimento",
)

# Dominios frecuentes para detectar typos de correo (gmail.com ≠ gmil.com).
_DOMINIOS_COMUNES = ("gmail.com", "hotmail.com", "outlook.com",
                     "yahoo.com", "icloud.com", "mail.udp.cl")


# ---------------------------------------------------------------------------
# Payloads interactivos de horarios
# ---------------------------------------------------------------------------
def _slot_button_label(s) -> str:
    """Etiqueta corta para botones/lista de WhatsApp."""
    return f"{_DIAS_ABR[s.weekday()]} {s.strftime('%d/%m')} {s.strftime('%H:%M')}"


def _interactive_slots(slots: list, idxs: list[int] | None = None) -> dict | None:
    """Botones nativos (≤3 opciones) o lista nativa agrupada por día (≤10).

    La numeración de título e id es ABSOLUTA respecto de slots_propuestos:
    el tap en WhatsApp entrega "N) <slot>" y calza con el texto numerado
    (match_slot lo resuelve por fecha+hora exacta).
    """
    if not slots:
        return None
    if idxs is None:
        idxs = list(range(len(slots)))
    idxs = [i for i in idxs if 0 <= i < len(slots)][:10]
    if not idxs:
        return None

    options = [
        {"id": f"slot_{i + 1}",
         "title": f"{i + 1}) {_slot_button_label(slots[i])}",
         "description": f"Asesoría a las {slots[i].strftime('%H:%M')} hrs"}
        for i in idxs
    ]

    if len(options) <= 3:
        return {"kind": "buttons",
                "buttons": [{"id": o["id"], "title": o["title"]} for o in options]}

    # Lista nativa: una sección por día (Meta soporta secciones múltiples)
    por_dia: dict = {}
    for i, o in zip(idxs, options):
        por_dia.setdefault(slots[i].date(), []).append(o)

    sections = [
        {"title": f"{_DIASEM[d.weekday()].capitalize()} {d.strftime('%d/%m')}",
         "rows": rows}
        for d, rows in sorted(por_dia.items())
    ]
    return {"kind": "list", "cta": "Ver horarios",
            "title": "Próximos horarios", "sections": sections}


# ---------------------------------------------------------------------------
# Aviso de privacidad para agendamiento directo
# ---------------------------------------------------------------------------
def _aviso_privacidad(state: AgentState) -> str | None:
    """Devuelve el texto del aviso SOLO si corresponde emitirlo ahora:
    - el cliente NO dio consentimiento explícito en la ficha de intake
      (presencia de intake_respuestas ≠ autorización — Ley 21.719), y
      - el flag persistido booking_privacidad_dicha aún no está levantado.

    v8.7 — FIX #8 (auditoría): antes bastaba con que intake_respuestas
    existiera (`bool(state.get("intake_respuestas"))`) para omitir el aviso.
    Pero iniciar_ficha pre-carga 'telefono' y sin_consentimiento conserva
    intake_respuestas aunque el consent haya sido explícitamente False —
    la presencia de la ficha no es prueba de autorización. Ahora se chequea
    el campo `consentimiento_datos is True` en lugar de la mera presencia.

    El texto vive en prompts.yaml (atencion.agenda_inicio_aviso); el hardcode
    previo aquí se elimina."""
    if (state.get("intake_respuestas") or {}).get("consentimiento_datos") is True:
        return None
    if state.get("booking_privacidad_dicha"):
        return None
    return _cfg()["atencion"]["agenda_inicio_aviso"]


# ---------------------------------------------------------------------------
# Validadores de captura (Fix F: capa semántica + capa sintáctica)
# ---------------------------------------------------------------------------
def _v_nombre(s: str) -> tuple[str | None, str | None]:
    """Valida que el texto sea un nombre propio, no una frase ni la
    descripción del caso. La capa semántica corre ANTES de la sintáctica.

    v8.13: si la capa compartida del padre está disponible, se aplica como
    tercer filtro (tokens completos), unificando el criterio de identidad
    con el del grafo padre.
    """
    s = (s or "").strip()
    n = _norm(s)

    # Capa semántica 1: rechazar intenciones / descripciones de caso
    if n in _FRASES_NO_NOMBRE:
        return None, ("parece una respuesta, no un nombre; "
                      "indique su nombre y apellido")
    if any(k in n for k in _KW_NO_NOMBRE):
        return None, ("eso parece describir su caso y no su nombre; "
                      "¿me indica solo su nombre y apellido?")

    # Capa semántica 2 (v8.13): filtro compartido por tokens completos
    if _candidato_es_nombre is not None and not _candidato_es_nombre(s):
        return None, ("eso parece describir su caso o su situación y no su "
                      "nombre; ¿me indica solo su nombre y apellido?")

    # Capa sintáctica: reglas ya existentes
    palabras = [p for p in s.split() if p]
    if len(palabras) < 2 or any(len(p) < 2 for p in palabras):
        return None, "indique su nombre y apellido (al menos dos palabras)"
    if len(palabras) > 6 or any(len(p) > 25 for p in palabras):
        return None, "el nombre parece ser una frase; indique solo nombre y apellido"
    return " ".join(p.capitalize() for p in palabras), None


def _v_email(s: str) -> tuple[str | None, str | None]:
    """Valida formato y detecta typos de dominio. Ante un typo, exige
    confirmación (no autocorrige — podría ser un dominio real raro).
    """
    e = (s or "").strip().lower().replace(" ", "")
    if not EMAIL_RE.fullmatch(e):
        return None, "el formato del correo no es válido (ejemplo: nombre@correo.cl)"

    dominio = e.split("@", 1)[1]
    sug = difflib.get_close_matches(dominio, _DOMINIOS_COMUNES, n=1, cutoff=0.84)
    if sug and sug[0] != dominio:
        return None, (f"¿quiso decir {e.split('@', 1)[0]}@{sug[0]}? "
                      "Confirme su correo, por favor")
    return e, None


def _v_modalidad(s: str) -> tuple[str | None, str | None]:
    t = _norm(s).rstrip(".").rstrip(")")
    if t in ("1", "online", "videollamada", "virtual", "meet", "google meet"):
        return "online", None
    if t in ("2", "presencial", "oficina", "en persona", "en la oficina"):
        return "presencial", None
    return None, "indique 1) Online o 2) Presencial"


# ---------------------------------------------------------------------------
# Precarga desde la ficha de intake
# ---------------------------------------------------------------------------
def _precargar_desde_intake(state: AgentState) -> dict:
    r = state.get("intake_respuestas") or {}
    out: dict = {}
    if not state.get("lead_nombre") and r.get("nombre"):
        val, _err = _v_nombre(str(r["nombre"]))
        if val:
            out["lead_nombre"] = val
    if not state.get("lead_email") and r.get("email"):
        val, _err = _v_email(str(r["email"]))
        if val:
            out["lead_email"] = val
    return out


# ---------------------------------------------------------------------------
# v8.13 — regla de skip por procedencia
# ---------------------------------------------------------------------------
def _nombre_autoriza_skip(state: AgentState) -> bool:
    """v8.13: skip del paso de nombre SOLO con identidad confiable
    (_contacto_confiable del padre). Fallback conservador: si el import del
    padre no está disponible, jamás omitir la pregunta."""
    if _contacto_confiable is None:
        return False
    nombre = _contacto_confiable(state)
    return nombre is not None and nombre == (
        state.get("lead_nombre") or (state.get("contacto") or {}).get("nombre"))


# ---------------------------------------------------------------------------
# Display de slots
# ---------------------------------------------------------------------------
def _slots(state: AgentState) -> list:
    return [s for s in (_parse_dt(x) for x in state.get("slots_propuestos") or [])
            if s]


def _slot_display(s) -> str:
    return f"{_DIASEM[s.weekday()]} {s.strftime('%d/%m a las %H:%M')}"


def _agrupar_por_dia(slots: list) -> list[tuple]:
    grupos: dict = {}
    for s in slots:
        grupos.setdefault(s.date(), []).append(s)
    return sorted(grupos.items())


def _opciones(slots: list) -> str:
    lineas, i = [], 0
    for _, dia_slots in _agrupar_por_dia(slots):
        primero = dia_slots[0]
        lineas.append(f"*{_DIASEM[primero.weekday()].capitalize()} "
                      f"{primero.strftime('%d/%m')}*")
        for s in dia_slots:
            i += 1
            lineas.append(f"  {i}) {s.strftime('%H:%M')}")
    return "\n".join(lineas)


def _opciones_indexadas(slots: list, idxs: list[int]) -> str:
    return "\n".join(f"  {i + 1}) {_slot_display(slots[i])}" for i in idxs)


# ---------------------------------------------------------------------------
# Disponibilidad
# ---------------------------------------------------------------------------
def _slots_dia(dia, franja: str | None) -> list:
    libres = horarios_disponibles(dia)
    if franja:
        a, b = FRANJA_HORAS[franja]
        libres = [s for s in libres if a <= s.hour < b]
    return libres


def _representativos(libres: list, k: int = AGENDA_HORAS_POR_DIA) -> list:
    if len(libres) <= k:
        return libres
    idxs = sorted({round(i * (len(libres) - 1) / (k - 1)) for i in range(k)})
    return [libres[i] for i in idxs]


def consultar_disponibilidad(state: AgentState) -> AgentState:
    d = state.get("booking_decision") or {}
    accion, off = d.get("accion"), d.get("dias_offset")
    hoy = datetime.now(GCAL_TZ).date()
    minimo_dias = (primer_dia_agendable() - hoy).days

    desde = state.get("agenda_ventana_desde") or 0
    pidio_hoy_turno = False
    if accion == "pedir_otra_fecha":
        if off is not None and off < minimo_dias:
            # v8.14: la política bloquea el día pedido antes de consultar cupos.
            pidio_hoy_turno = True
            desde = minimo_dias
        else:
            desde = off if off is not None else desde + AGENDA_SLOTS_VENTANA_DIAS
    desde = max(desde, minimo_dias)
    franja = d.get("franja") or state.get("booking_franja")

    # Preserva el pedido para hoy hecho antes de la captura del wizard.
    pidio_hoy = pidio_hoy_turno or bool(state.get("agenda_mismo_dia"))

    if desde > AGENDA_VENTANA_MAX_DIAS:
        return {"booking_signal": "ventana_agotada",
                "agenda_dia_sin_cupos": None, "agenda_mismo_dia": None}

    dia_pedido = (hoy + timedelta(days=off)
                  if accion == "pedir_otra_fecha" and off is not None
                  and not pidio_hoy_turno else None)

    elegidos, dias_ok, libres_pedido = [], 0, None
    for delta in range(desde, AGENDA_VENTANA_MAX_DIAS + 1):
        if dias_ok >= AGENDA_DIAS_POR_TANDA:
            break
        f = hoy + timedelta(days=delta)
        libres = _slots_dia(f, franja)
        if dia_pedido is not None and f == dia_pedido:
            libres_pedido = libres
        if libres:
            elegidos.extend(_representativos(libres))
            dias_ok += 1

    if not elegidos:
        return {"booking_signal": "ventana_agotada", "booking_franja": franja,
                "agenda_dia_sin_cupos": None, "agenda_mismo_dia": None}

    nuevos = [s.isoformat() for s in elegidos]
    if nuevos == (state.get("slots_propuestos") or []):
        logger.info("[booking] tanda idéntica re-propuesta → duda lateral")
        return {"booking_signal": "tanda_repetida",
                "agenda_dia_sin_cupos": None, "agenda_mismo_dia": None}

    sin_cupos = None
    if dia_pedido is not None and libres_pedido == []:
        sin_cupos = f"{_DIASEM[dia_pedido.weekday()]} {dia_pedido.strftime('%d/%m')}"

    return {"slots_propuestos": nuevos,
            "agenda_ventana_desde": desde,
            "booking_franja": franja,
            "agenda_dia_sin_cupos": sin_cupos,
            "agenda_mismo_dia": True if pidio_hoy else None}


def _intro_proponer_slots(state: AgentState, señal: str | None,
                          sin_cupos: str | None,
                          mismo_dia: bool = False) -> str:
    """Texto introductorio cuando los horarios se muestran por interactive.
    No incluye la lista numerada — esa vive en los botones/lista nativos."""
    atn = _cfg()["atencion"]
    nombre = _primer_nombre(state.get("lead_nombre"))

    if señal == "slot_stale":
        base = atn["agenda_slot_ocupado"].format(nombre=nombre, opciones="")
    else:
        base = atn["agenda_proponer_slots"].format(nombre=nombre, opciones="")
        # El aviso de política tiene prioridad sobre el aviso de cupos.
        if mismo_dia:
            base = f"{atn['agenda_mismo_dia'].strip()}\n\n{base}"
        elif sin_cupos:
            base = (f"Para *{sin_cupos}* no me quedan horas, "
                    f"pero tengo estas alternativas:\n\n{base}")

    return base.rstrip()


def proponer_slots(state: AgentState) -> AgentState:
    atn = _cfg()["atencion"]
    slots = _slots(state)
    señal = state.get("booking_signal")
    mismo_dia = bool(state.get("agenda_mismo_dia"))  # v8.14
    interactive = _interactive_slots(slots)

    if interactive is None:
        # Fallback textual (p.ej. CLI/web sin botones nativos)
        response = atn["agenda_proponer_slots"].format(
            nombre=_primer_nombre(state.get("lead_nombre")),
            opciones=_opciones(slots))
        if mismo_dia and señal != "slot_stale":
            response = f"{atn['agenda_mismo_dia'].strip()}\n\n{response}"
    else:
        response = _intro_proponer_slots(
            state, señal, state.get("agenda_dia_sin_cupos"), mismo_dia)

    _guardar_ai(state, response)
    return {"response": response,
            "response_bubbles": [response],
            "response_interactive": interactive,
            "booking_stage": "propuesta",
            "booking_signal": None,
            "agenda_dia_sin_cupos": None,
            "agenda_mismo_dia": None,  # v8.14: el aviso se consume aquí
            "booking_match": None,
            "booking_match_candidatos": [],
            "booking_attempts": 0,
            "messages": [AIMessage(content=response)],
            "asistente_presentado": True}


# ---------------------------------------------------------------------------
# Wizard de captura: cadena con skip por precarga
# ---------------------------------------------------------------------------
def pedir_nombre(state: AgentState, _pre: dict | None = None) -> AgentState:
    """Paso 1 del wizard y ÚNICO punto de emisión del aviso de privacidad.

    v8.13: el skip ya no depende de la mera presencia de lead_nombre.
    Solo se omite la pregunta si:
      a) el nombre vino validado de la ficha de intake (precarga con
         _v_nombre, origen registrado como "intake_ficha"), o
      b) lead_nombre existente es de origen confiable
         (_contacto_confiable: wizard_directo / mi_nombre_es / confirmado).
    Un nombre heredado sin procedencia (legacy) o semánticamente inválido
    NO autoriza skip: se repregunta. Precisión > cobertura.
    """
    pre = {**(_pre or {}), **_precargar_desde_intake(state)}

    skip_intake = bool(pre.get("lead_nombre"))
    skip_confiable = (not skip_intake and bool(state.get("lead_nombre"))
                      and _nombre_autoriza_skip(state))

    if skip_intake or skip_confiable:
        if skip_intake and not (state.get("contacto") or {}).get("nombre_origen"):
            # v8.13: registrar la procedencia la primera vez que la ficha
            # de intake alimenta el wizard
            pre["contacto"] = {**(state.get("contacto") or {}),
                               "nombre": pre["lead_nombre"],
                               "nombre_origen": "intake_ficha"}
        return {**pre, **pedir_email({**state, **pre}, _pre=pre)}

    atn = _cfg()["atencion"]
    aviso = _aviso_privacidad(state)
    burbujas = [aviso] if aviso else []
    burbujas.append(atn["agenda_pedir_nombre"])
    response = "\n\n".join(burbujas)
    _guardar_ai(state, response)

    out = {**pre,
           "response": response,
           "response_bubbles": burbujas,
           "response_interactive": None,
           "booking_stage": "captura_nombre",
           "messages": [AIMessage(content=response)],
           "asistente_presentado": True}
    if aviso:
        out["booking_privacidad_dicha"] = True
    return out


def pedir_email(state: AgentState, _pre: dict | None = None) -> AgentState:
    """Paso 2 del wizard. Emite SOLO agenda_pedir_email (v8.3)."""
    pre = {**(_pre or {}), **_precargar_desde_intake(state)}

    if pre.get("lead_email") or state.get("lead_email"):
        return {**pre, **pedir_modalidad({**state, **pre}, _pre=pre)}

    atn = _cfg()["atencion"]
    response = atn["agenda_pedir_email"]
    _guardar_ai(state, response)
    return {**pre,
            "response": response,
            "response_bubbles": [response],
            "response_interactive": None,
            "booking_stage": "captura_email",
            "messages": [AIMessage(content=response)],
            "asistente_presentado": True}


def pedir_modalidad(state: AgentState, _pre: dict | None = None) -> AgentState:
    """Paso 3 del wizard. Emite SOLO agenda_pedir_modalidad."""
    atn = _cfg()["atencion"]
    pre = _pre or {}

    burbujas: list[str] = []
    if pre:
        burbujas.append("De su registro ya tengo "
                        + " y ".join(_PRECARGA_LABELS[k] for k in pre
                                     if k in _PRECARGA_LABELS)
                        + "; solo me falta la modalidad:")
    burbujas.append(atn["agenda_pedir_modalidad"])
    response = "\n\n".join(burbujas)
    _guardar_ai(state, response)

    return {**pre,
            "response": response,
            "response_bubbles": burbujas,
            "response_interactive": _BOTONES_MODALIDAD,
            "booking_stage": "captura_modalidad",
            "messages": [AIMessage(content=response)],
            "asistente_presentado": True}


def procesar_captura(state: AgentState) -> AgentState:
    atn = _cfg()["atencion"]
    stage = state.get("booking_stage")
    decision = state.get("booking_decision") or {}
    raw = (state.get("query") or "").strip()

    init = {}
    if not state.get("agenda_started_en"):
        consent_dado = ((state.get("intake_respuestas") or {})
                        .get("consentimiento_datos") is True)

        init = {"agenda_started_en": datetime.now(GCAL_TZ).isoformat(),
                "agenda_ventana_desde": 0,
                "booking_attempts": 0,
                "booking_franja": None,
                "booking_match": None,
                "booking_match_candidatos": [],
                "slots_propuestos": [],
                "booking_privacidad_dicha": bool(state.get("booking_privacidad_dicha"))
                                            or consent_dado}

    updates = {**init}

    if stage == "captura_nombre":
        nombre = decision.get("nombre") or raw
        val, err = _v_nombre(nombre)
        if err:
            response = f"No fue posible registrar su nombre: {err}. {atn['agenda_pedir_nombre']}"
            _guardar_ai(state, response)
            return {**updates, "response": response,
                    "response_bubbles": [response],
                    "response_interactive": None,
                    "messages": [AIMessage(content=response)],
                    "asistente_presentado": True}
        res = pedir_email({**state, **updates, "lead_nombre": val})
        return {**updates, "lead_nombre": val, **res,
                # v8.13: nombre capturado directamente por el wizard →
                # máxima confianza; autoriza skip en sesiones futuras.
                "contacto": {**(state.get("contacto") or {}),
                             "nombre": val,
                             "nombre_origen": "wizard_directo"}}

    if stage == "captura_email":
        email = decision.get("email") or raw
        val, err = _v_email(email)
        if err:
            response = f"No fue posible registrar su correo: {err}. {atn['agenda_pedir_email']}"
            _guardar_ai(state, response)
            return {**updates, "response": response,
                    "response_bubbles": [response],
                    "response_interactive": None,
                    "messages": [AIMessage(content=response)],
                    "asistente_presentado": True}
        res = pedir_modalidad({**state, **updates, "lead_email": val})
        return {**updates, "lead_email": val, **res}

    if stage == "captura_modalidad":
        modalidad = decision.get("modalidad") or raw
        val, err = _v_modalidad(modalidad)
        if err:
            response = f"No fue posible registrar la modalidad: {err}. {atn['agenda_pedir_modalidad']}"
            _guardar_ai(state, response)
            return {**updates, "response": response,
                    "response_bubbles": [response],
                    "response_interactive": _BOTONES_MODALIDAD,
                    "messages": [AIMessage(content=response)],
                    "asistente_presentado": True}
        updates["lead_modalidad"] = val

        estado_intermedio = {**state, **updates, "booking_stage": "propuesta",
                             "booking_decision": {"accion": "entregar_datos"}}
        disponibilidad = consultar_disponibilidad(estado_intermedio)

        if disponibilidad.get("booking_signal") == "ventana_agotada":
            oferta = ofrecer_ejecutiva({**estado_intermedio, **disponibilidad})
            return {**updates, **disponibilidad, **oferta}

        pack = proponer_slots({**estado_intermedio, **disponibilidad})
        return {**updates, **disponibilidad, **pack}

    return pedir_nombre({**state, **updates})


def reintentar_eleccion(state: AgentState) -> AgentState:
    atn = _cfg()["atencion"]
    slots = _slots(state)
    interactive = _interactive_slots(slots)

    if interactive is None:
        response = atn["agenda_reintento_slots"].format(opciones=_opciones(slots))
    else:
        response = atn["agenda_reintento_slots"].format(opciones="").rstrip()

    _guardar_ai(state, response)
    return {"response": response,
            "response_bubbles": [response],
            "response_interactive": interactive,
            "booking_attempts": (state.get("booking_attempts") or 0) + 1,
            "messages": [AIMessage(content=response)],
            "asistente_presentado": True}


def aclarar_eleccion(state: AgentState) -> AgentState:
    atn = _cfg()["atencion"]
    slots = _slots(state)
    idxs = [i for i in (state.get("booking_match_candidatos") or [])
            if 0 <= i < len(slots)]
    interactive = _interactive_slots(slots, idxs)

    if interactive is None:
        response = atn["agenda_eleccion_ambigua"].format(
            opciones=_opciones_indexadas(slots, idxs))
    else:
        response = atn["agenda_eleccion_ambigua"].format(opciones="").rstrip()

    _guardar_ai(state, response)
    return {"response": response,
            "response_bubbles": [response],
            "response_interactive": interactive,
            "booking_attempts": (state.get("booking_attempts") or 0) + 1,
            "messages": [AIMessage(content=response)],
            "asistente_presentado": True}


def responder_lateral(state: AgentState) -> AgentState:
    atn = _cfg()["atencion"]
    try:
        prompt = ChatPromptTemplate.from_messages([
            ("system", atn["agenda_lateral_system"]),
            MessagesPlaceholder("history"),
            ("human", "{query}"),
        ])
        respuesta = (prompt | LLM).invoke({
            "query": state["query"],
            "history": _recent_messages(state, k=6)[:-1],
            "opciones": _opciones(_slots(state)) or "(aún sin horarios)",
        }).content
    except Exception as e:
        logger.exception("[booking] respuesta lateral falló: %s", e)
        respuesta = ("La asesoría dura 30 a 45 minutos y puede ser online por Meet "
                     "o presencial en nuestra oficina.")
    _guardar_ai(state, respuesta)
    return {"response": respuesta,
            "response_bubbles": [respuesta],
            "response_interactive": None,
            "messages": [AIMessage(content=respuesta)],
            "asistente_presentado": True}


# ---------------------------------------------------------------------------
# Cancelación de cita (Fix E)
# ---------------------------------------------------------------------------
def cancelar_cita(state: AgentState) -> AgentState:
    """Atiende la intención del cliente de cancelar su cita.

    Espera en state['booking_decision']['evento_id'] el evento a cancelar.
    Si no viene, intenta cancelar la cita vigente más próxima del thread.
    """
    atn = _cfg()["atencion"]
    tid = state.get("thread_id", "")
    decision = state.get("booking_decision") or {}
    evento_id = decision.get("evento_id") or (state.get("booking") or {}).get("evento_id")

    if not evento_id:
        # Buscar la cita vigente más próxima en la base de datos
        try:
            from sqlalchemy import text
            with _get_engine().connect() as conn:
                row = conn.execute(
                    text("""
                        SELECT evento_id FROM bookings
                        WHERE thread_id = :tid
                          AND status = 'confirmed'
                          AND inicio_cita > now()
                        ORDER BY inicio_cita
                        LIMIT 1
                    """),
                    {"tid": normalize_thread_id(tid)},
                ).fetchone()
                conn.commit()
            if row:
                evento_id = row[0]
            else:
                response = "No encontré una cita vigente para cancelar."
                _guardar_ai(state, response)
                return {
                    "response": response,
                    "response_bubbles": [response],
                    "response_interactive": None,
                    "messages": [AIMessage(content=response)],
                    "asistente_presentado": True,
                    **RESET_BOOKING,
                }
        except Exception:
            logger.exception("[booking] cancelar_cita: fallo al buscar cita vigente")
            response = "No pude consultar su cita en este momento. Intente más tarde."
            _guardar_ai(state, response)
            return {
                "response": response,
                "response_bubbles": [response],
                "response_interactive": None,
                "messages": [AIMessage(content=response)],
                "asistente_presentado": True,
                **RESET_BOOKING,
            }

    ok = cancel_booking(tid, evento_id)
    if ok:
        response = atn.get("agenda_cancelada", "Su cita ha sido cancelada. Si desea, puedo agendar una nueva.")
    else:
        response = ("No pudo cancelarse la cita en este momento. "
                    "Si lo prefiere, una ejecutiva puede ayudarle.")

    _guardar_ai(state, response)
    return {
        "response": response,
        "response_bubbles": [response],
        "response_interactive": None,
        "messages": [AIMessage(content=response)],
        "asistente_presentado": True,
        **RESET_BOOKING,
    }


# ---------------------------------------------------------------------------
# Confirmación y creación
# ---------------------------------------------------------------------------
def confirmar_y_crear(state: AgentState) -> AgentState:
    atn = _cfg()["atencion"]

    if not state.get("lead_nombre"):
        return pedir_nombre(state)
    if not state.get("lead_email"):
        return pedir_email(state)
    if not state.get("lead_modalidad"):
        return pedir_modalidad(state)

    slots = _slots(state)
    if not slots or state.get("booking_match") is None:
        response = atn["agenda_reintento_slots"].format(opciones="(sin horarios)")
        _guardar_ai(state, response)
        return {
            "response": response,
            "response_bubbles": [response],
            "response_interactive": None,
            "booking_stage": "propuesta",
            "messages": [AIMessage(content=response)],
            "asistente_presentado": True,
        }

    elegido = slots[state["booking_match"]]
    hoy = datetime.now(GCAL_TZ).date()
    tid = state.get("thread_id", "")
    telefono = _telefono_cliente(state)

    # ---- control de compensación: solo creaciones nuevas ----
    evento_creado_ahora = None
    evento = None
    decision = None

    try:
        with booking_confirmation(tid) as conn:
            vigente = get_booking_for_confirmation(conn, tid, elegido)
            misma_hora = vigente is not None and vigente["inicio_cita"] == elegido

            if misma_hora:
                local = elegido.astimezone(GCAL_TZ)
                hora_fin = vigente["hora_fin"]
                evento = EventoAsesoria(
                    evento_id=vigente["evento_id"],
                    html_link=vigente["html_link"] or "",
                    meet_link=vigente["meet_link"],
                    fecha=local.strftime("%d/%m/%Y"),
                    hora_inicio=local.strftime("%H:%M"),
                    hora_fin=hora_fin.strftime("%H:%M") if isinstance(hora_fin, time) else str(hora_fin),
                    modalidad_label=vigente["modalidad"] or "",
                )
            else:
                if vigente:
                    evento_id = vigente["evento_id"]
                else:
                    ultimo_booking = get_last_booking_id(conn, tid) or "primera"
                    thread_id = normalize_thread_id(tid)
                    evento_id = sha256(
                        f"asesoria:{thread_id}:{ultimo_booking}".encode()
                    ).hexdigest()

                actual = consultar_evento_asesoria(
                    evento_id, permitir_ausente=vigente is None,
                )
                if actual and actual[1] == elegido:
                    evento = actual[0]
                else:
                    if elegido not in horarios_disponibles(elegido.date()):
                        # v8.14: tras medianoche, la política también puede
                        # dejar fuera un horario que aún figuraba en la propuesta.
                        logger.warning("[booking] slot %s se ocupó post-propuesta", elegido)
                        return {
                            "booking_signal": "slot_stale",
                            "booking_match": None,
                            "booking_franja": "manana" if elegido.hour < 13 else "tarde",
                            "agenda_ventana_desde": max(
                                (primer_dia_agendable() - hoy).days,
                                (elegido.date() - hoy).days,
                            ),
                            "agenda_dia_sin_cupos": None,
                        }

                    if REQUIERE_APROBACION_AGENDAMIENTO:
                        from langgraph.types import interrupt

                        decision = interrupt(HitlPayload(
                            tipo=TipoHITL.APROBACION_AGENDAMIENTO.value,
                            thread_id=tid,
                            query=state["query"],
                            detalle=f"El cliente eligió {_slot_display(elegido)}. ¿Aprobar la confirmación?",
                            lead={
                                "nombre": state["lead_nombre"],
                                "email": state["lead_email"],
                                "modalidad": state.get("lead_modalidad"),
                            },
                            categoria=state.get("category", "otro"),
                            urgencia=state.get("urgency", "media"),
                        ))

                    if decision is None or decision.get("aprobado"):
                        if actual:
                            evento = reagendar_evento(evento_id, elegido)
                        else:
                            evento = crear_evento_asesoria(
                                LeadCalendar(
                                    nombre=state["lead_nombre"],
                                    email=state["lead_email"],
                                    telefono=telefono,
                                    modalidad=state["lead_modalidad"],
                                    categoria=state.get("category"),
                                    motivo=state.get("clf_reason"),
                                ),
                                inicio=elegido,
                                evento_id=evento_id,
                            )
                            # Marcar solo creaciones nuevas (no reagendados).
                            if evento is not None:
                                evento_creado_ahora = evento

                        if evento is None:
                            actual = consultar_evento_asesoria(
                                evento_id, permitir_ausente=vigente is None,
                            )
                            if actual and actual[1] == elegido:
                                evento = actual[0]

            if evento is not None:
                payload = {
                    **evento.model_dump(),
                    "cliente_nombre": state["lead_nombre"],
                    "cliente_email": state["lead_email"],
                    "cliente_telefono": telefono,
                    "inicio_cita": elegido.isoformat(),
                }
                if not misma_hora:
                    persist_booking(conn, tid, payload)
                mark_booking_conversion(conn, evento.evento_id)
    except GraphInterrupt:
        raise
    except Exception:
        logger.exception("[booking] no se pudo confirmar la cita")
        if evento_creado_ahora is not None:
            try:
                cancelar_evento(evento_creado_ahora.evento_id)
                logger.warning(
                    "[booking] evento huérfano %s cancelado por fallo de persistencia",
                    evento_creado_ahora.evento_id,
                )
            except Exception:
                logger.exception(
                    "[booking] no se pudo cancelar el huérfano %s",
                    evento_creado_ahora.evento_id,
                )
        evento = None

    # ---- Fix E: limpiar citas duplicadas heredadas (vía alterna) ----
    if evento is not None:
        cancelar_bookings_duplicados(tid, evento.evento_id)

    if decision is not None and not decision.get("aprobado"):
        response = (
            "Gracias por su interés. Una ejecutiva se contactará para "
            "coordinar la cita. " + (decision.get("nota", ""))
        ).strip()
        _guardar_ai(state, response)

        upsert_lead(
            thread_id=tid,
            intake_respuestas={
                "nombre": state["lead_nombre"],
                "email": state["lead_email"],
                "telefono": telefono,
            },
            completed=False,
            notificar_crm=False,
        )

        nota_revisor = (decision.get("nota") or "").strip()
        insert_escalation(
            thread_id=tid,
            summary=(
                f"El cliente eligió una asesoría para {_slot_display(elegido)} "
                f"({state.get('lead_modalidad', 'online')}), pero la confirmación "
                f"del evento fue rechazada en aprobación humana. "
                f"El cliente espera que una ejecutiva lo contacte. "
                f"Email: {state['lead_email']}. "
                f"Teléfono: {telefono or 'no disponible'}. "
                + (f"Nota del revisor: {nota_revisor}" if nota_revisor else "")
            ).strip(),
            motivo="aprobacion_agendamiento_rechazada",
            notificar=True,
        )

        return {
            "response": response,
            "response_bubbles": [response],
            "response_interactive": None,
            "messages": [AIMessage(content=response)],
            "asistente_presentado": True,
            **RESET_BOOKING,
        }

    if evento is None:
        response = (
            "No pude verificar la cita en este momento. Si lo prefiere, "
            "una ejecutiva puede revisar la confirmación."
        )
        _guardar_ai(state, response)
        return {
            "response": response,
            "response_bubbles": [response],
            "response_interactive": None,
            "messages": [AIMessage(content=response)],
            "asistente_presentado": True,
            **RESET_BOOKING,
        }

    if evento.meet_link:
        modalidad_linea = f"Videollamada por Google Meet: {evento.meet_link}"
    elif "presencial" in evento.modalidad_label.casefold():
        modalidad_linea = f"Presencial en nuestra oficina: {DIRECCION_OFICINA}"
    else:
        modalidad_linea = "El enlace de Google Meet estará en la invitación de Calendar."

    response = atn["agenda_confirmada"].format(
        nombre=_primer_nombre(state["lead_nombre"]),
        fecha=evento.fecha,
        hora_inicio=evento.hora_inicio,
        hora_fin=evento.hora_fin,
        modalidad_linea=modalidad_linea,
        html_link=evento.html_link,
    )

    upsert_lead(thread_id=tid, intake_respuestas={
        **(state.get("intake_respuestas") or {}),
        "nombre": state["lead_nombre"],
        "email": state["lead_email"],
        "telefono": telefono,
    })

    # Notificación best-effort: nunca cancela la cita si Meta falla.
    try:
        notify_persisted_booking(tid, payload)
    except Exception:
        logger.exception("[booking] notificación de booking falló")

    try:
        from integrations.sheetdb import actualizar_booking
        actualizar_booking({**state, "booking": payload})
    except Exception as e:
        logger.exception("[booking] SheetDB (fallback) falló: %s", e)

    _guardar_ai(state, response)
    return {
        "response": response,
        "response_bubbles": [response],
        "response_interactive": None,
        "booking": payload,
        "closed": False,
        "messages": [AIMessage(content=response)],
        "asistente_presentado": True,
        **RESET_BOOKING,
    }


def ofrecer_ejecutiva(state: AgentState) -> AgentState:
    atn = _cfg()["atencion"]
    response = atn["agenda_sin_horarios"]
    _guardar_ai(state, response)
    return {
        "response": response,
        "response_bubbles": [response],
        "response_interactive": None,
        "messages": [AIMessage(content=response)],
        "asistente_presentado": True,
        **RESET_BOOKING,
    }


def cerrar_booking(state: AgentState) -> AgentState:
    atn = _cfg()["atencion"]
    response = atn["agenda_abortado"]
    _guardar_ai(state, response)
    return {
        "response": response,
        "response_bubbles": [response],
        "response_interactive": None,
        "messages": [AIMessage(content=response)],
        "asistente_presentado": True,
        **RESET_BOOKING,
    }