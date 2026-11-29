"""Tests de integridad del flujo de booking (Fixes E, G).

Verifica:
- No se duplican eventos de Calendar al reagendar
- insert_booking retorna éxito/fracaso
- confirmar_y_crear compensa cancelando el evento si falla la BD
- mark_booking_conversion es atómica
"""
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from core.db_client import (
    booking_confirmation,
    get_booking_for_confirmation,
    get_last_booking_id,
    insert_booking,
    mark_booking_conversion,
    persist_booking,
)
from core.threads import normalize_thread_id
from graph.booking.nodes import confirmar_y_crear
from tools.google_calendar import EventoAsesoria


@pytest.fixture
def mock_evento():
    return EventoAsesoria(
        evento_id="evt_test_123",
        html_link="https://calendar.google.com/event?eid=evt_test_123",
        meet_link="https://meet.google.com/abc-defg-hij",
        fecha="25/12/2026",
        hora_inicio="10:00",
        hora_fin="10:30",
        modalidad_label="💻 Online (Google Meet)",
    )


def test_insert_booking_retorna_false_sin_evento_id():
    """Fix G: sin evento_id debe retornar False, no None."""
    result = insert_booking("wa-56912345678", {})
    assert result is False


def test_insert_booking_retorna_true_o_false(caplog):
    """Fix G: retorno booleano explícito."""
    # Caso exitoso simulado
    booking = {
        "evento_id": "evt_ok",
        "fecha": "25/12/2026",
        "hora_inicio": "10:00",
        "hora_fin": "10:30",
        "modalidad": "online",
        "meet_link": "https://meet.google.com/abc",
        "html_link": "https://calendar.google.com/evt_ok",
        "cliente_nombre": "Juan",
        "cliente_email": "juan@test.com",
        "inicio_cita": datetime.now().isoformat(),
    }
    
    with patch("core.db_client.notify_booking", return_value=True):
        with patch("core.db_client._get_engine") as mock_engine:
            mock_conn = MagicMock()
            mock_conn.execute.return_value.fetchone.return_value = (1,)
            mock_engine.return_value.connect.return_value.__enter__ = lambda self: self
            mock_engine.return_value.connect.return_value.__exit__ = lambda *args: None
            mock_engine.return_value.connect.return_value = mock_conn
            
            result = insert_booking("wa-56912345678", booking)
            assert result is True


def test_mark_booking_conversion_solo_con_booking_existente():
    """mark_booking_conversion no marca agendado si no hay booking."""
    tid = f"test-conv-{__import__('uuid').uuid4().hex[:12]}"
    
    upsert_conversation(tid, channel="cli", status="open")
    
    mark_booking_conversion(MagicMock(), "evento_inexistente_999")
    
    from core.db_client import _get_engine
    from sqlalchemy import text
    
    with _get_engine().connect() as conn:
        row = conn.execute(
            text("SELECT status FROM conversations WHERE thread_id = :tid"),
            {"tid": tid},
        ).fetchone()
    
    assert row.status == "open"


def test_confirmar_y_crear_cancela_evento_si_insert_booking_falla(
    mock_evento,
):
    """Fix G: si la BD falla, se cancela el evento huérfano de Calendar."""
    state = {
        "thread_id": "wa-56912345678",
        "query": "confirmo",
        "lead_nombre": "Juan Pérez",
        "lead_email": "juan@test.com",
        "lead_modalidad": "online",
        "booking_match": 0,
        "slots_propuestos": [(datetime.now() + timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat()],
        "booking_stage": "propuesta",
        "messages": [],
        "response": None,
    }

    with patch("graph.booking.nodes._slots") as mock_slots:
        mock_slots.return_value = [datetime.now() + timedelta(days=1).replace(hour=10, minute=0)]
        
        with patch("graph.booking.nodes.crear_evento_asesoria", return_value=mock_evento):
            with patch("graph.booking.nodes.insert_booking", return_value=False):
                with patch("graph.booking.nodes.cancelar_evento") as mock_cancel:
                    with patch("graph.booking.nodes.horarios_disponibles", return_value=[datetime.now() + timedelta(days=1).replace(hour=10, minute=0)]):
                        with patch("graph.booking.nodes.consultar_evento_asesoria", return_value=None):
                            out = confirmar_y_crear(state)
                            
                            mock_cancel.assert_called_once_with("evt_test_123")
                            assert out.get("booking_signal") == "creacion_fallida"


def test_confirmar_y_crear_no_duplica_misma_hora(mock_evento):
    """Fix E: si ya existe booking a la misma hora, no crea evento nuevo."""
    tid = "wa-56912345678"
    elegido = datetime.now() + timedelta(days=1)
    elegido = elegido.replace(hour=10, minute=0, second=0, microsecond=0)
    
    with patch("graph.booking.nodes.booking_confirmation") as mock_cm:
        mock_conn = MagicMock()
        mock_cm.return_value.__enter__ = lambda self: self
        mock_cm.return_value.__exit__ = lambda *args: None
        mock_cm.return_value.connect.return_value = mock_conn  # se ignora por el patch
        
        with patch("graph.booking.nodes.get_booking_for_confirmation") as mock_get:
            mock_get.return_value = {
                "id": "booking_1",
                "evento_id": "evt_existente",
                "inicio_cita": elegido,
                "hora_fin": "10:30",
                "html_link": "https://calendar.google.com/existente",
                "meet_link": "https://meet.google.com/existente",
                "modalidad": "online",
            }
            
            with patch("graph.booking.nodes.crear_evento_asesoria") as mock_crear:
                state = {
                    "thread_id": tid,
                    "query": "1",
                    "lead_nombre": "Juan",
                    "lead_email": "juan@test.com",
                    "lead_modalidad": "online",
                    "booking_match": 0,
                    "slots_propuestos": [elegido.isoformat()],
                    "booking_stage": "propuesta",
                    "messages": [],
                }
                
                with patch("graph.booking.nodes._slots", return_value=[elegido]):
                    out = confirmar_y_crear(state)
                    
                    mock_crear.assert_not_called()
                    assert out.get("booking") is not None
