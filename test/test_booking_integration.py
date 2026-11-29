"""Test de integridad conversations.status ↔ bookings.status.

Requiere la migración 001_booking_status.sql aplicada.
Se saltea automáticamente si no hay DATABASE_URL.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="requiere DATABASE_URL configurada",
)


def test_conversaciones_agendadas_coinciden_con_bookings_confirmados():
    from sqlalchemy import text
    from core.db_client import _get_engine

    with _get_engine().connect() as conn:
        # Conversaciones con al menos un booking confirmed futuro
        conv_con_cita = conn.execute(text("""
            SELECT COUNT(DISTINCT b.conversation_id)
            FROM bookings b
            WHERE b.status = 'confirmed'
              AND b.inicio_cita > now()
        """)).scalar()

        # Conversaciones marcadas como agendado
        conv_agendadas = conn.execute(text("""
            SELECT COUNT(*)
            FROM conversations
            WHERE status = 'agendado'
              AND closed_at IS NULL
        """)).scalar()

    assert conv_con_cita == conv_agendadas, (
        f"Inconsistencia: {conv_con_cita} conversaciones tienen cita confirmed "
        f"vs {conv_agendadas} conversaciones en status='agendado'. "
        f"Revisar bookings huérfanos o conversaciones sin cita viva."
    )


def test_bookings_cancelled_tienen_cancelled_at():
    """Toda cita cancelada debe tener timestamp de cancelación."""
    from sqlalchemy import text
    from core.db_client import _get_engine

    with _get_engine().connect() as conn:
        malos = conn.execute(text("""
            SELECT COUNT(*)
            FROM bookings
            WHERE status = 'cancelled'
              AND cancelled_at IS NULL
        """)).scalar()

    assert malos == 0, f"Hay {malos} bookings cancelados sin cancelled_at"


def test_no_hay_bookings_duplicados_confirmados_por_thread():
    """Un thread no debe tener más de una cita confirmed futura simultánea."""
    from sqlalchemy import text
    from core.db_client import _get_engine

    with _get_engine().connect() as conn:
        duplicados = conn.execute(text("""
            SELECT thread_id, COUNT(*) AS n
            FROM bookings
            WHERE status = 'confirmed'
              AND inicio_cita > now()
            GROUP BY thread_id
            HAVING COUNT(*) > 1
        """)).fetchall()

    assert len(duplicados) == 0, (
        f"Threads con múltiples citas confirmed: {duplicados}"
    )
