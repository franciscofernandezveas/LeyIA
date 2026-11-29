# tests/test_reconciliacion_status.py
"""Smoke test de consistencia status ↔ bookings."""
from sqlalchemy import text

from core.db_client import _get_engine


def test_conversaciones_agendadas_coinciden_con_bookings():
    """KPI de salud: count(bookings) == count(conversations agendadas)."""
    with _get_engine().connect() as conn:
        conv_con_cita = conn.execute(text("""
            SELECT COUNT(DISTINCT conversation_id)
            FROM bookings
            WHERE cancelled_at IS NULL
        """)).scalar()
        
        conv_agendadas = conn.execute(text("""
            SELECT COUNT(*)
            FROM conversations
            WHERE status = 'agendado'
        """)).scalar()
        
        # Permite pequeña ventana de asincronía, pero no debe ser 4:1 como antes
        ratio = conv_con_cita / max(conv_agendadas, 1)
        assert ratio <= 1.2, (
            f"Inconsistencia: {conv_con_cita} bookings vs {conv_agendadas} "
            f"conversaciones agendadas. Ejecutar reconciliación SQL."
        )
