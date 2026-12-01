"""test/test_agenda_anticipacion.py — Política de anticipación (mínimo 1 día).

Cubre el checklist de la implementación:
  v6    tools/google_calendar.py — day-block + primer_dia_agendable
  v8.14 graph/booking/nodes.py   — interpretación + UX one-shot
  v4.6  graph/booking/planner.py — fix colisión dias_offset=0 (slots vencidos)
  v1.10 graph/utils.py           — RESET_BOOKING + contrato _cfg()
  v5.3.0 prompts.yaml            — plantilla agenda_mismo_dia

Objetivo bajo test: la regla es inviolable (vive en la herramienta), se
comunica una sola vez (one-shot + resets) y la config falla al boot.

Notas de robustez temporal:
- Varios tests dependen del día de semana real. Cuando el resultado exige
  un día hábil específico ("mañana") y mañana cae fin de semana, se salta
  con pytest.skip en vez de acoplar el test al calendario.
- El parser de fechas de slot_match hace rollover de año en fechas
  pasadas; el test que lo verifica se salta los primeros días de enero.

Ejecutar:
    pytest tests/test_agenda_anticipacion.py -v
"""
from datetime import date, datetime, time, timedelta
from unittest.mock import MagicMock, Mock, patch

import pytest

from tools.google_calendar import (
    ANTICIPACION_MIN_DIAS,
    CALENDAR_ID,
    LeadCalendar,
    TZ as GCAL_TZ,
    crear_evento_asesoria,
    horarios_disponibles,
    primer_dia_agendable,
    proximos_slots,
    reagendar_evento,
)
from graph.booking.nodes import consultar_disponibilidad, confirmar_y_crear, proponer_slots
from graph.booking.planner import booking_planner
from graph.slot_match import extraer_dias_offset
from graph.utils import REQUIRED_KEYS, RESET_BOOKING, RESET_SESION_NUEVA, TEMPLATE_ARGS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
POLITICA_MARKER = "POLITICA_ANTICIPACION_NO_MISMO_DIA"


def _hoy() -> date:
    return datetime.now(GCAL_TZ).date()


def _dt(dia: date, hora: int = 10) -> datetime:
    """Datetime aware en la TZ del estudio."""
    return datetime.combine(dia, time(hora, 0), tzinfo=GCAL_TZ)


def _fake_horarios(dia: date) -> list[datetime]:
    """Emula horarios_disponibles sano: un slot a las 10:00 en día hábil,
    [] en fin de semana."""
    if dia.weekday() >= 5:
        return []
    return [_dt(dia, 10)]


def _service_freebusy_vacio() -> MagicMock:
    """Servicio Calendar mockeado con agenda completamente libre."""
    svc = MagicMock()
    (svc.freebusy.return_value.query.return_value.execute
     .return_value) = {"calendars": {CALENDAR_ID: {"busy": []}}}
    return svc


def _state_consulta(decision: dict | None = None, **kw) -> dict:
    base = {
        "booking_decision": decision or {"accion": "entregar_datos"},
        "agenda_ventana_desde": 0,
        "slots_propuestos": [],
        "booking_franja": None,
    }
    return {**base, **kw}


def _state_propuesta(slots: list[datetime], **kw) -> dict:
    base = {
        "thread_id": "wa-56900000000",
        "query": "1",
        "messages": [],
        "lead_nombre": "Juan Pérez",
        "lead_email": "juan@test.com",
        "lead_modalidad": "online",
        "booking_stage": "propuesta",
        "slots_propuestos": [s.isoformat() for s in slots],
        "agenda_ventana_desde": 1,
        "booking_franja": None,
        "booking_match": None,
        "booking_match_candidatos": [],
        "booking_signal": None,
    }
    return {**base, **kw}


@pytest.fixture
def mock_atencion():
    """Mismo patrón que test_booking_nodes.py, sumando la plantilla nueva
    con un marcador distintivo para assert de presencia/ausencia."""
    with patch("graph.booking.nodes._cfg") as mock_cfg:
        mock_cfg.return_value = {
            "atencion": {
                "agenda_mismo_dia": f"{POLITICA_MARKER}.",
                "agenda_proponer_slots": "{nombre}, horarios:\n{opciones}",
                "agenda_slot_ocupado": "Slot ocupado {opciones}",
                "agenda_reintento_slots": "Reintento {opciones}",
                "agenda_eleccion_ambigua": "Ambigua {opciones}",
                "agenda_confirmada": "Ok {nombre} {fecha} {hora_inicio} {hora_fin} {modalidad_linea} {html_link}",
            }
        }
        yield


@pytest.fixture
def mock_booking_confirmation():
    with patch("graph.booking.nodes.booking_confirmation") as mock_cm:
        conn = MagicMock()
        mock_cm.return_value.__enter__ = Mock(return_value=conn)
        mock_cm.return_value.__exit__ = Mock(return_value=False)
        yield conn


# ===========================================================================
# CAPA 1 — Herramienta (v6): la regla es inviolable
# ===========================================================================
class TestHerramientaBloqueaMismoDia:
    def test_horarios_hoy_siempre_vacio_sin_consultar_api(self):
        """horarios_disponibles(hoy) == [] y el día ni siquiera llega a
        freebusy (el guard corre antes que la API)."""
        with patch("tools.google_calendar._api_resource") as mock_api:
            assert horarios_disponibles(_hoy()) == []
            mock_api.assert_not_called()

    def test_horarios_ayer_vacio(self):
        with patch("tools.google_calendar._api_resource") as mock_api:
            assert horarios_disponibles(_hoy() - timedelta(days=1)) == []
            mock_api.assert_not_called()

    def test_horarios_manana_habil_si_tiene_slots(self):
        """Control positivo: mañana hábil SÍ entrega slots (la regla no
        rompió la disponibilidad normal)."""
        manana = _hoy() + timedelta(days=1)
        if manana.weekday() >= 5:
            pytest.skip("mañana es fin de semana")
        with patch("tools.google_calendar._api_resource",
                   return_value=_service_freebusy_vacio()):
            slots = horarios_disponibles(manana)
        assert slots and all(s.date() == manana for s in slots)

    def test_proximos_slots_nunca_hoy(self):
        """Checklist 'proximos_slots(): primer slot ≥ mañana'."""
        with patch("tools.google_calendar._api_resource",
                   return_value=_service_freebusy_vacio()):
            slots = proximos_slots()
        assert slots, "debería haber slots en los próximos días hábiles"
        assert min(s.date() for s in slots) >= primer_dia_agendable()

    def test_crear_evento_rechaza_mismo_dia(self):
        """Defensa en profundidad: escritura bloqueada sin tocar la API."""
        lead = LeadCalendar(nombre="Juan Pérez", email="juan@test.com")
        with patch("tools.google_calendar._api_resource") as mock_api:
            out = crear_evento_asesoria(lead, inicio=datetime.now(GCAL_TZ))
            assert out is None
            mock_api.assert_not_called()

    def test_reagendar_rechaza_mismo_dia(self):
        with patch("tools.google_calendar._api_resource") as mock_api:
            out = reagendar_evento("evt_x", datetime.now(GCAL_TZ))
            assert out is None
            mock_api.assert_not_called()


# ===========================================================================
# CAPA 1b — Contrato del parser que sostiene la semántica off==0 ⟺ "hoy"
# ===========================================================================
class TestContratoDiasOffset:
    """La política interpreta off==0 como "el cliente pidió hoy". Estos
    tests fijan que el parser mantiene ese contrato (nunca negativos)."""

    def test_hoy_es_cero(self):
        assert extraer_dias_offset("quiero hora hoy", _hoy()) == 0

    def test_este_dia_de_hoy_es_cero(self):
        nombre = ("lunes", "martes", "miercoles", "jueves",
                  "viernes", "sabado", "domingo")[_hoy().weekday()]
        assert extraer_dias_offset(f"este {nombre}", _hoy()) == 0

    def test_manana_es_uno(self):
        assert extraer_dias_offset("mañana a las 10", _hoy()) == 1

    def test_fecha_pasada_hace_rollover_positivo(self):
        pasada = _hoy() - timedelta(days=5)
        if pasada.year < _hoy().year:
            pytest.skip("borde de año nuevo")
        off = extraer_dias_offset(pasada.strftime("%d/%m"), _hoy())
        assert off is not None and off > 300, f"rollover esperado, vino {off}"

    @pytest.mark.parametrize("nombre", ["lunes", "martes", "miercoles",
                                        "jueves", "viernes", "sabado",
                                        "domingo"])
    def test_dias_semana_nunca_negativos(self, nombre):
        off = extraer_dias_offset(f"el {nombre}", _hoy())
        assert 0 <= off <= 7


# ===========================================================================
# CAPA 2 — Planner (v4.6): el fix de colisión dias_offset=0
# ===========================================================================
class TestPlannerSlotsVencidos:
    def test_guard_slots_vencidos_no_es_pedido_de_hoy(self):
        """Regresión del bug de colisión: slots vencidos → regenerar desde
        el primer día agendable, SIN marcar la política de anticipación."""
        ayer = _hoy() - timedelta(days=1)
        state = _state_propuesta(slots=[_dt(ayer, 10)])
        with patch("graph.booking.planner._ahora_iso", return_value=""):
            out = booking_planner(state)

        d = out["booking_decision"]
        assert d["accion"] == "pedir_otra_fecha"
        assert d["dias_offset"] == ANTICIPACION_MIN_DIAS   # antes 0 → falso "+hoy"
        assert not out.get("agenda_mismo_dia")


# ===========================================================================
# CAPA 2b — Planner (P3 opcional): "hoy" dicho en la entrada del wizard
# ===========================================================================
class TestPlannerEntradaConHoy:
    @staticmethod
    def _state_entrada(query: str) -> dict:
        return {"query": query, "booking_stage": None, "messages": [],
                "thread_id": "wa-56900000000"}

    def test_entrada_quiero_hora_hoy_prende_flag(self):
        out = booking_planner(self._state_entrada("quiero hora hoy"))
        assert out["booking_decision"]["accion"] == "iniciar_wizard"
        assert out.get("agenda_mismo_dia") is True

    def test_entrada_neutra_no_prende_flag(self):
        out = booking_planner(self._state_entrada("quiero agendar una hora"))
        assert not out.get("agenda_mismo_dia")

    def test_entrada_manana_no_prende_flag(self):
        """'Mañana' es agendable: no hay política que explicar."""
        out = booking_planner(self._state_entrada("quiero hora mañana"))
        assert not out.get("agenda_mismo_dia")


# ===========================================================================
# CAPA 3 — consultar_disponibilidad (v8.14)
# ===========================================================================
class TestConsultarDisponibilidad:
    def test_propuesta_inicial_nunca_parte_hoy(self):
        """Clamp: aunque agenda_ventana_desde=0, la ventana parte mañana."""
        with patch("graph.booking.nodes.horarios_disponibles",
                   side_effect=_fake_horarios):
            out = consultar_disponibilidad(_state_consulta())
        fechas = [datetime.fromisoformat(s).date() for s in out["slots_propuestos"]]
        assert min(fechas) >= primer_dia_agendable()
        assert out.get("agenda_mismo_dia") is None

    def test_pedir_hoy_marca_flag_y_propone_desde_manana(self):
        """La fila central del checklist: 'hoy a las 17:30'."""
        state = _state_consulta({"accion": "pedir_otra_fecha", "dias_offset": 0})
        with patch("graph.booking.nodes.horarios_disponibles",
                   side_effect=_fake_horarios):
            out = consultar_disponibilidad(state)
        assert out["agenda_mismo_dia"] is True
        assert out["agenda_dia_sin_cupos"] is None   # NO es "sin cupos": es política
        fechas = [datetime.fromisoformat(s).date() for s in out["slots_propuestos"]]
        assert min(fechas) >= primer_dia_agendable()

    def test_pedir_manana_no_marca_flag(self):
        manana = _hoy() + timedelta(days=1)
        if manana.weekday() >= 5:
            pytest.skip("mañana es fin de semana (eso es sin_cupos, test aparte)")
        state = _state_consulta({"accion": "pedir_otra_fecha", "dias_offset": 1})
        with patch("graph.booking.nodes.horarios_disponibles",
                   side_effect=_fake_horarios):
            out = consultar_disponibilidad(state)
        assert out.get("agenda_mismo_dia") is None
        assert out["agenda_dia_sin_cupos"] is None   # mañana hábil tiene slots

    def test_pedir_sabado_sigue_siendo_sin_cupos(self):
        """Comportamiento preexistente intacto: día no hábil pedido
        explícitamente → 'sin cupos', no política."""
        delta_sabado = (5 - _hoy().weekday()) % 7 or 7
        dia = _hoy() + timedelta(days=delta_sabado)
        state = _state_consulta({"accion": "pedir_otra_fecha",
                                 "dias_offset": delta_sabado})
        with patch("graph.booking.nodes.horarios_disponibles",
                   side_effect=_fake_horarios):
            out = consultar_disponibilidad(state)
        assert out.get("agenda_mismo_dia") is None
        assert out["agenda_dia_sin_cupos"] == f"sábado {dia.strftime('%d/%m')}"

    def test_flag_de_entrada_se_conserva_hasta_la_propuesta(self):
        """P3: el flag prendido por el planner en la entrada atraviesa
        consultar sin consumirse (lo consume proponer_slots)."""
        state = _state_consulta(agenda_mismo_dia=True)
        with patch("graph.booking.nodes.horarios_disponibles",
                   side_effect=_fake_horarios):
            out = consultar_disponibilidad(state)
        assert out["agenda_mismo_dia"] is True


# ===========================================================================
# CAPA 4 — proponer_slots: prefijo one-shot
# ===========================================================================
class TestProponerSlotsPrefijoPolitica:
    def test_con_flag_antepone_politica_y_la_consome(self, mock_atencion):
        slots = [_dt(_hoy() + timedelta(days=1), 10)]
        state = _state_propuesta(slots, agenda_mismo_dia=True)
        with patch("graph.booking.nodes._guardar_ai"):
            out = proponer_slots(state)
        assert POLITICA_MARKER in out["response"]
        assert out["agenda_mismo_dia"] is None          # ← one-shot consumido

    def test_sin_flag_no_hay_prefijo(self, mock_atencion):
        slots = [_dt(_hoy() + timedelta(days=1), 10)]
        state = _state_propuesta(slots)
        with patch("graph.booking.nodes._guardar_ai"):
            out = proponer_slots(state)
        assert POLITICA_MARKER not in out["response"]

    def test_one_shot_segunda_propuesta_ya_no_repite(self, mock_atencion):
        """Insistencia del cliente ("es que quiero hoy") → la AUSENCIA de
        horarios de hoy persuade, no la repetición del mensaje."""
        slots = [_dt(_hoy() + timedelta(days=1), 10)]
        state = _state_propuesta(slots, agenda_mismo_dia=True)
        with patch("graph.booking.nodes._guardar_ai"):
            primera = proponer_slots(state)
            segunda = proponer_slots({**state, **primera})
        assert POLITICA_MARKER in primera["response"]
        assert POLITICA_MARKER not in segunda["response"]


# ===========================================================================
# CAPA 4b — Cadena completa planner → consultar → proponer
# ===========================================================================
class TestCadenaHoyEnPropuesta:
    def test_hoy_a_las_1730_recorre_toda_la_cadena(self, mock_atencion):
        """Simula el turno real: cliente en propuesta dice 'hoy a las 17:30'
        → planner fast-path (0-LLM) → política → propuesta desde mañana con
        prefijo explicativo, consumido una sola vez."""
        slots_futuros = [_dt(_hoy() + timedelta(days=1), 10),
                         _dt(_hoy() + timedelta(days=2), 16)]
        state = _state_propuesta(slots_futuros, query="hoy a las 17:30")

        d = booking_planner(state)["booking_decision"]
        assert d["accion"] == "pedir_otra_fecha"
        assert d["dias_offset"] == 0                     # "hoy" genuino

        with patch("graph.booking.nodes.horarios_disponibles",
                   side_effect=_fake_horarios):
            disp = consultar_disponibilidad({**state, "booking_decision": d})
        assert disp["agenda_mismo_dia"] is True

        with patch("graph.booking.nodes._guardar_ai"):
            prop = proponer_slots({**state, **disp})
        assert POLITICA_MARKER in prop["response"]
        assert prop["agenda_mismo_dia"] is None
        nuevas_fechas = [datetime.fromisoformat(s).date()
                         for s in disp["slots_propuestos"]]
        assert min(nuevas_fechas) >= primer_dia_agendable()


# ===========================================================================
# CAPA 5 — Estado (v1.10): el one-shot no se fuga entre flujos
# ===========================================================================
class TestResetHigiene:
    def test_reset_booking_limpia_el_flag(self):
        assert "agenda_mismo_dia" in RESET_BOOKING
        assert RESET_BOOKING["agenda_mismo_dia"] is None

    def test_reset_sesion_nueva_limpia_el_flag(self):
        """RESET_SESION_NUEVA compone RESET_BOOKING: heredado gratis."""
        assert "agenda_mismo_dia" in RESET_SESION_NUEVA
        assert RESET_SESION_NUEVA["agenda_mismo_dia"] is None


# ===========================================================================
# CAPA 6 — Config (v1.10 + v5.3.0): fallar al boot, nunca en conversación
# ===========================================================================
class TestContratoConfig:
    def test_plantillas_registradas_en_required_keys(self):
        assert "agenda_mismo_dia" in REQUIRED_KEYS["atencion"]
        assert "agenda_cancelada" in REQUIRED_KEYS["atencion"]

    def test_plantillas_sin_placeholders(self):
        assert TEMPLATE_ARGS["atencion.agenda_mismo_dia"] == set()
        assert TEMPLATE_ARGS["atencion.agenda_cancelada"] == set()

    def test_cfg_real_carga_con_las_plantillas(self):
        """Integración con el prompts.yaml real del repo: si la plantilla
        no está, esto revienta AQUÍ (boot) y no en producción."""
        from graph.utils import _cfg
        _cfg.cache_clear()
        cfg = _cfg()
        assert cfg["atencion"]["agenda_mismo_dia"].strip()
        assert cfg["atencion"]["agenda_cancelada"].strip()


# ===========================================================================
# CAPA 7 — E2E: confirmación de slot stale tras medianoche
# ===========================================================================
class TestStaleTrasMedianoche:
    def test_confirmar_slot_de_ayer_cae_en_stale(self, mock_booking_confirmation):
        """El cliente recibió horas ayer y confirma hoy 00:30. El stale-check
        usa la función REAL de la herramienta (el día de ayer ya no es
        agendable → []) → re-propuesta desde mañana, sin crear evento."""
        ayer = _dt(_hoy() - timedelta(days=1), 10)
        state = _state_propuesta([ayer], booking_match=0)

        with (
            patch("graph.booking.nodes._telefono_cliente", return_value="+56900000000"),
            patch("graph.booking.nodes.get_booking_for_confirmation", return_value=None),
            patch("graph.booking.nodes.get_last_booking_id", return_value=None),
            patch("graph.booking.nodes.consultar_evento_asesoria", return_value=None),
            # N.B.: horarios_disponibles NO se mockea a propósito — es la
            # integración real con el day-block de la herramienta (v6).
            patch("graph.booking.nodes.crear_evento_asesoria") as mock_crear,
            patch("graph.booking.nodes.reagendar_evento") as mock_reagendar,
            patch("graph.booking.nodes._guardar_ai"),
        ):
            out = confirmar_y_crear(state)

        mock_crear.assert_not_called()
        mock_reagendar.assert_not_called()
        assert out["booking_signal"] == "slot_stale"
        assert out["booking_match"] is None
        assert out["agenda_ventana_desde"] == ANTICIPACION_MIN_DIAS  # clamp: max(1, -1)
        assert out["agenda_dia_sin_cupos"] is None
