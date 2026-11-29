"""Tests de regresión para el estado de conversación (Fixes A, B, C).

Verifica que:
- _upsert_conversacion_abierta no pase status="open"
- upsert_conversation no degrade 'agendado' -> 'escalado'/'open'
- closed=True solo toca closed_at, no status

Esta versión usa mocks: no requiere DATABASE_URL ni conexión a Supabase.
"""
import inspect
from unittest.mock import MagicMock, patch

import pytest

from core.db_client import upsert_conversation
from graph.utils import _upsert_conversacion_abierta


@pytest.fixture
def mock_db_engine():
    """Reemplaza el engine de PostgreSQL por un mock y captura las queries."""
    import core.db_client as db

    original_engine = db._engine
    db._engine = None

    mock_conn = MagicMock()
    mock_conn.execute.return_value.rowcount = 1
    mock_conn.commit.return_value = None

    mock_engine = MagicMock()
    mock_cm = MagicMock()
    mock_cm.__enter__ = lambda self: mock_conn
    mock_cm.__exit__ = lambda *args: False
    mock_engine.connect.return_value = mock_cm

    try:
        with patch.object(db, "_get_engine", return_value=mock_engine):
            yield mock_conn
    finally:
        db._engine = original_engine


def _extract_update_sql(mock_conn):
    """Devuelve el texto de todas las sentencias UPDATE concatenadas."""
    sqls = []
    for call in mock_conn.execute.call_args_list:
        stmt = call.args[0]
        sqls.append(str(stmt))
    return " ".join(sqls)


def test_upsert_conversacion_abierta_no_toca_status():
    """Fix A: el helper de apertura nunca debe pasar status."""
    with patch("graph.utils.upsert_conversation") as mock_upsert:
        _upsert_conversacion_abierta("wa-56912345678")
        mock_upsert.assert_called_once()
        kwargs = mock_upsert.call_args.kwargs
        assert "status" not in kwargs
        assert kwargs["channel"] == "whatsapp"


def test_upsert_conversation_no_degrada_agendado(mock_db_engine):
    """Fix B: agendado es terminal; SQL conserva status='agendado'."""
    import core.db_client as db

    tid = "test-status-abc123"

    # Simulamos: open -> agendado -> open -> escalado
    db.upsert_conversation(tid, channel="cli", status="open")
    db.upsert_conversation(tid, status="agendado")
    db.upsert_conversation(tid, status="open")
    db.upsert_conversation(tid, status="escalado", summary="resumen", closed=True)

    update_sql = _extract_update_sql(mock_db_engine)
    assert "UPDATE conversations" in update_sql
    assert "WHEN status = 'agendado' THEN status" in update_sql


def test_cierre_sesion_conserva_agendado(mock_db_engine):
    """Fix C: closed=True sin status no genera effective_status='closed'."""
    import core.db_client as db

    tid = "test-closed-abc123"

    db.upsert_conversation(tid, channel="cli", status="open")
    db.upsert_conversation(tid, status="agendado")
    db.upsert_conversation(tid, closed=True)

    # Verificar que NO hay derivación a 'closed' en el código fuente
    source = inspect.getsource(db.upsert_conversation)
    assert 'effective_status = "closed"' not in source
    assert "if closed and status is None:" not in source


def test_mensaje_post_agendamiento_conserva_status(mock_db_engine):
    """Escenario real: 'gracias' tras agendar no borra agendado (Fix A + B)."""
    import core.db_client as db

    tid = "test-gracias-abc123"

    db.upsert_conversation(tid, channel="cli", status="open")
    db.upsert_conversation(tid, status="agendado")
    _upsert_conversacion_abierta(tid)

    update_sql = _extract_update_sql(mock_db_engine)
    assert "UPDATE conversations" in update_sql
    assert "status = CASE" in update_sql
    assert "WHEN status = 'agendado' THEN status" in update_sql
    assert "ELSE COALESCE(:status, status)" in update_sql
