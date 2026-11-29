"""Tests unitarios del sub-agente BOOKING (Fix E + Fix G).

Ejecutar:
    pytest tests/test_booking_nodes.py -v
"""

from datetime import datetime, timedelta
from unittest.mock import MagicMock, Mock, patch

import pytest

from graph.booking.nodes import cancelar_cita, confirmar_y_crear
from tools.google_calendar import EventoAsesoria, TZ as GCAL_TZ


@pytest.fixture(autouse=True)
def mock_atencion():
    """Evita depender de la configuración real de plantillas."""
    with patch("graph.booking.nodes._cfg") as mock_cfg:
        mock_cfg.return_value = {
            "atencion": {
                "agenda_confirmada": (
                    "Confirmado {nombre} el {fecha} de {hora_inicio} a {hora_fin}. "
                    "{modalidad_linea} {html_link}"
                ),
                "agenda_cancelada": "Su cita ha sido cancelada.",
                "agenda_reintento_slots": "Opciones: {opciones}",
                "agenda_sin_horarios": "No tengo horarios.",
                "agenda_abortado": "Ok.",
                "agenda_proponer_slots": "Horarios: {opciones}",
                "agenda_pedir_nombre": "Nombre?",
                "agenda_pedir_email": "Email?",
                "agenda_pedir_modalidad": "Modalidad?",
                "agenda_eleccion_ambigua": "Elija: {opciones}",
                "agenda_slot_ocupado": "Slot ocupado.",
                "agenda_lateral_system": "Eres un asistente.",
            }
        }
        yield


@pytest.fixture
def mock_booking_confirmation():
    """Simula booking_confirmation + la conexión de SQLAlchemy."""
    with patch("graph.booking.nodes.booking_confirmation") as mock_cm:
        conn = MagicMock()
        mock_cm.return_value.__enter__ = Mock(return_value=conn)
        mock_cm.return_value.__exit__ = Mock(return_value=False)
        yield conn


@pytest.fixture
def base_state():
    return {
        "thread_id": "wa-56937582584",
        "query": "1",
        "lead_nombre": "Juan Pérez",
        "lead_email": "juan@test.com",
        "lead_modalidad": "online",
        "booking_match": 0,
        "booking_stage": "propuesta",
        "category": "pension_alimentos",
        "clf_reason": "asesoría test",
        "messages": [],
    }


def _slot(delta_days=2):
    """Slot alineado a hora exacta y en la zona del calendario."""
    base = datetime.now(GCAL_TZ) + timedelta(days=delta_days)
    return base.replace(hour=10, minute=0, second=0, microsecond=0)


def _slot_iso(delta_days=2):
    return _slot(delta_days).isoformat()


def _evento(slot, evento_id="evt_abc123"):
    return EventoAsesoria(
        evento_id=evento_id,
        html_link=f"https://calendar.google.com/event?eid={evento_id}",
        meet_link="https://meet.google.com/abc-defg-hij",
        fecha=slot.strftime("%d/%m/%Y"),
        hora_inicio=slot.strftime("%H:%M"),
        hora_fin=(slot + timedelta(minutes=30)).strftime("%H:%M"),
        modalidad_label="💻 Online (Google Meet)",
    )


def _state_con_slot(base_state, slot):
    return {**base_state, "slots_propuestos": [slot.isoformat()]}


# ---------------------------------------------------------------------------
# Fix G — compensación transaccional
# ---------------------------------------------------------------------------
def test_confirmar_y_crear_persiste_y_marca_conversion(mock_booking_confirmation, base_state):
    slot = _slot()
    evento = _evento(slot)

    with (
        patch("graph.booking.nodes._telefono_cliente", return_value="+56912345678"),
        patch("graph.booking.nodes.get_booking_for_confirmation", return_value=None),
        patch("graph.booking.nodes.get_last_booking_id", return_value=None),
        patch("graph.booking.nodes.consultar_evento_asesoria", return_value=None),
        patch("graph.booking.nodes.horarios_disponibles", return_value=[slot]),
        patch("graph.booking.nodes.crear_evento_asesoria", return_value=evento) as mock_crear,
        patch("graph.booking.nodes.reagendar_evento") as mock_reagendar,
        patch("graph.booking.nodes.persist_booking") as mock_persist,
        patch("graph.booking.nodes.mark_booking_conversion") as mock_mark,
        patch("graph.booking.nodes.cancelar_evento") as mock_cancelar,
        patch("graph.booking.nodes.cancelar_bookings_duplicados") as mock_dup,
        patch("graph.booking.nodes.notify_persisted_booking"),
        patch("graph.booking.nodes.upsert_lead"),
        patch("graph.booking.nodes._guardar_ai"),
    ):
        out = confirmar_y_crear(_state_con_slot(base_state, slot))

        mock_crear.assert_called_once()
        mock_reagendar.assert_not_called()
        mock_persist.assert_called_once()
        mock_mark.assert_called_once_with(mock_booking_confirmation, evento.evento_id)
        mock_cancelar.assert_not_called()
        mock_dup.assert_called_once_with(base_state["thread_id"], evento.evento_id)
        assert out["booking"]["evento_id"] == evento.evento_id


def test_confirmar_y_crear_cancela_evento_huerfano_si_persist_falla(mock_booking_confirmation, base_state):
    slot = _slot()
    evento = _evento(slot)

    with (
        patch("graph.booking.nodes._telefono_cliente", return_value="+56912345678"),
        patch("graph.booking.nodes.get_booking_for_confirmation", return_value=None),
        patch("graph.booking.nodes.get_last_booking_id", return_value=None),
        patch("graph.booking.nodes.consultar_evento_asesoria", return_value=None),
        patch("graph.booking.nodes.horarios_disponibles", return_value=[slot]),
        patch("graph.booking.nodes.crear_evento_asesoria", return_value=evento),
        patch("graph.booking.nodes.persist_booking", side_effect=RuntimeError("BD caída")),
        patch("graph.booking.nodes.cancelar_evento") as mock_cancelar,
        patch("graph.booking.nodes.cancelar_bookings_duplicados") as mock_dup,
        patch("graph.booking.nodes.notify_persisted_booking"),
        patch("graph.booking.nodes.upsert_lead"),
        patch("graph.booking.nodes._guardar_ai"),
    ):
        out = confirmar_y_crear(_state_con_slot(base_state, slot))

        mock_cancelar.assert_called_once_with(evento.evento_id)
        mock_dup.assert_not_called()
        assert "booking" not in out
        assert (
            "no pude verificar" in out["response"].lower()
            or "ejecutiva" in out["response"].lower()
        )


def test_confirmar_y_crear_reagendar_no_compensa_si_falla(mock_booking_confirmation, base_state):
    """Si reagendar_evento falla, NO se compensa la cita anterior."""
    slot = _slot()
    evento_id_viejo = "evt_viejo_123"
    # Evento existe en Calendar pero con hora distinta → entrará por reagendar
    actual = (_evento(slot, evento_id_viejo), slot + timedelta(minutes=30))

    with (
        patch("graph.booking.nodes._telefono_cliente", return_value="+56912345678"),
        patch("graph.booking.nodes.get_booking_for_confirmation", return_value=None),
        patch("graph.booking.nodes.get_last_booking_id", return_value="booking_viejo"),
        patch("graph.booking.nodes.consultar_evento_asesoria", return_value=actual),
        patch("graph.booking.nodes.horarios_disponibles", return_value=[slot]),
        patch("graph.booking.nodes.reagendar_evento", return_value=None) as mock_reagendar,
        patch("graph.booking.nodes.crear_evento_asesoria") as mock_crear,
        patch("graph.booking.nodes.cancelar_evento") as mock_cancelar,
        patch("graph.booking.nodes.cancelar_bookings_duplicados"),
        patch("graph.booking.nodes.notify_persisted_booking"),
        patch("graph.booking.nodes.upsert_lead"),
        patch("graph.booking.nodes._guardar_ai"),
    ):
        out = confirmar_y_crear(_state_con_slot(base_state, slot))

        mock_reagendar.assert_called_once()
        mock_crear.assert_not_called()
        mock_cancelar.assert_not_called()
        assert "booking" not in out


# ---------------------------------------------------------------------------
# Idempotencia — misma hora
# ---------------------------------------------------------------------------
def test_confirmar_y_crear_misma_hora_no_persiste_de_nuevo(mock_booking_confirmation, base_state):
    slot = _slot()
    vigente = {
        "id": "booking_1",
        "evento_id": "evt_existente",
        "inicio_cita": slot,
        "hora_fin": (slot + timedelta(minutes=30)).time(),
        "html_link": "https://calendar.google.com/event?eid=evt_existente",
        "meet_link": "https://meet.google.com/existente",
        "modalidad": "💻 Online (Google Meet)",
    }

    with (
        patch("graph.booking.nodes._telefono_cliente", return_value="+56912345678"),
        patch("graph.booking.nodes.get_booking_for_confirmation", return_value=vigente),
        patch("graph.booking.nodes.crear_evento_asesoria") as mock_crear,
        patch("graph.booking.nodes.reagendar_evento") as mock_reagendar,
        patch("graph.booking.nodes.persist_booking") as mock_persist,
        patch("graph.booking.nodes.mark_booking_conversion") as mock_mark,
        patch("graph.booking.nodes.cancelar_bookings_duplicados"),
        patch("graph.booking.nodes.notify_persisted_booking"),
        patch("graph.booking.nodes.upsert_lead"),
        patch("graph.booking.nodes._guardar_ai"),
    ):
        out = confirmar_y_crear(_state_con_slot(base_state, slot))

        mock_crear.assert_not_called()
        mock_reagendar.assert_not_called()
        mock_persist.assert_not_called()
        mock_mark.assert_called_once_with(mock_booking_confirmation, vigente["evento_id"])
        assert out["booking"]["evento_id"] == vigente["evento_id"]


# ---------------------------------------------------------------------------
# Fix E — limpieza de duplicados heredados
# ---------------------------------------------------------------------------
def test_confirmar_y_crear_limpia_duplicados_heredados(mock_booking_confirmation, base_state):
    slot = _slot()
    evento = _evento(slot)

    with (
        patch("graph.booking.nodes._telefono_cliente", return_value="+56912345678"),
        patch("graph.booking.nodes.get_booking_for_confirmation", return_value=None),
        patch("graph.booking.nodes.get_last_booking_id", return_value=None),
        patch("graph.booking.nodes.consultar_evento_asesoria", return_value=None),
        patch("graph.booking.nodes.horarios_disponibles", return_value=[slot]),
        patch("graph.booking.nodes.crear_evento_asesoria", return_value=evento),
        patch("graph.booking.nodes.persist_booking"),
        patch("graph.booking.nodes.mark_booking_conversion"),
        patch("graph.booking.nodes.cancelar_bookings_duplicados") as mock_dup,
        patch("graph.booking.nodes.notify_persisted_booking"),
        patch("graph.booking.nodes.upsert_lead"),
        patch("graph.booking.nodes._guardar_ai"),
    ):
        confirmar_y_crear(_state_con_slot(base_state, slot))
        mock_dup.assert_called_once_with(base_state["thread_id"], evento.evento_id)


# ---------------------------------------------------------------------------
# Fix E — cancelación de cita desde el nodo
# ---------------------------------------------------------------------------
def test_cancelar_cita_con_evento_id_cancela(base_state):
    evento_id = "evt_a_cancelar"

    with (
        patch("graph.booking.nodes._get_engine"),
        patch("graph.booking.nodes.cancel_booking") as mock_cancel,
        patch("graph.booking.nodes._guardar_ai"),
    ):
        state = {
            **base_state,
            "booking_decision": {"accion": "cancelar", "evento_id": evento_id},
        }
        out = cancelar_cita(state)

        mock_cancel.assert_called_once_with(base_state["thread_id"], evento_id)
        assert "cancelada" in out["response"].lower() or "ejecutiva" in out["response"].lower()


def test_cancelar_cita_busca_evento_vigente_cuando_no_hay_evento_id(base_state):
    evento_id = "evt_unico"
    inicio_cita = _slot()

    fake_row = MagicMock()
    fake_row.__getitem__ = Mock(side_effect=lambda i: {0: evento_id, 1: inicio_cita}[i])

    with (
        patch("graph.booking.nodes._get_engine") as mock_engine,
        patch("graph.booking.nodes.cancel_booking") as mock_cancel,
        patch("graph.booking.nodes._guardar_ai"),
    ):
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = fake_row
        mock_engine.return_value.connect.return_value.__enter__ = Mock(return_value=conn)
        mock_engine.return_value.connect.return_value.__exit__ = Mock(return_value=False)

        state = {**base_state, "booking_decision": {"accion": "cancelar"}}
        out = cancelar_cita(state)

        mock_cancel.assert_called_once_with(base_state["thread_id"], evento_id)
        assert "cancelada" in out["response"].lower() or "ejecutiva" in out["response"].lower()
