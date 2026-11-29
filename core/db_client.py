"""core/db_client.py — Cliente PostgreSQL/Supabase para datos de negocio.

Persiste:
  - conversations: hilo completo (una fila por SESIÓN de 24h)
  - messages: cada mensaje humano/AI
  - leads: ficha de intake ACTIVA por thread_id (ciclo nuevo → el caso
    anterior se archiva en metadata['casos_anteriores'])
  - escalations: handoffs a ejecutiva (una por CONVERSACIÓN + motivo)
  - bookings: citas creadas en Google Calendar (una por evento_id)

Regla de oro SQL (psycopg3): un parámetro NUNCA debe aparecer más de una
vez en la misma sentencia sin CAST, o PostgreSQL lanza AmbiguousParameter.
Por eso las banderas derivadas (category_is_specific / nuevo_ciclo)
se computan en Python y se pasan como parámetros distintos.

Todas las operaciones son best-effort: no lanzan excepción hacia el grafo.

Nota driver: psycopg3. Tras el pooler en modo transacción los prepared
 statements colisionan entre sesiones (DuplicatePreparedStatement), por eso
el engine se crea con prepare_threshold=None — mismo criterio que
core.persistence.build_postgres_checkpointer.

REQUIERE migración (migración_001_booking_status.sql):
  - CREATE TYPE booking_status AS ENUM ('confirmed','cancelled','no_show','completed')
  - bookings: ADD COLUMN status booking_status NOT NULL DEFAULT 'confirmed'
  - bookings: ADD COLUMN cancelled_at timestamptz NULL
  - bookings: DROP unique(thread_id); ADD unique(evento_id)
  - escalations: DROP unique(thread_id); ADD unique parcial
    (conversation_id, motivo) WHERE conversation_id IS NOT NULL
"""
import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import QueuePool

from core.threads import normalize_thread_id

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")
_engine: Engine | None = None

# Subquery que devuelve el conversation_id "correspondiente":
#   - La sesión ACTIVA si existe (caso normal).
#   - Fallback: la última sesión conocida.
_CONV_ID_SQL = """
    COALESCE(
        (SELECT c.id FROM conversations c
         WHERE c.thread_id = :thread_id AND c.closed_at IS NULL
         ORDER BY c.created_at DESC LIMIT 1),
        (SELECT c.id FROM conversations c
         WHERE c.thread_id = :thread_id
         ORDER BY c.created_at DESC LIMIT 1)
    )
"""


def _get_engine() -> Engine:
    global _engine
    if _engine is None:
        raw = DATABASE_URL or ""
        if not raw:
            raise RuntimeError("DATABASE_URL no está configurada")

        cleaned = raw.replace("?pgbouncer=true", "").replace("&pgbouncer=true", "")
        if cleaned.endswith("?"):
            cleaned = cleaned[:-1]

        _engine = create_engine(
            cleaned,
            poolclass=QueuePool,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
            pool_recycle=3600,
            connect_args={"prepare_threshold": None},
        )
    return _engine


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    return str(val)[:5000]


# ---------------------------------------------------------------------------
# CONVERSATIONS
# ---------------------------------------------------------------------------
def get_active_conversation_id(thread_id: str) -> str | None:
    """ID de la sesión activa (closed_at IS NULL) para el thread.
    None si no hay sesión o si la BD falla (best-effort)."""
    try:
        thread_id = normalize_thread_id(thread_id)
        with _get_engine().connect() as conn:
            row = conn.execute(
                text("""
                    SELECT id FROM conversations
                    WHERE thread_id = :tid AND closed_at IS NULL
                    ORDER BY created_at DESC LIMIT 1
                """),
                {"tid": thread_id},
            ).fetchone()
            return str(row[0]) if row else None
    except Exception as e:
        logger.warning("[db] get_active_conversation_id falló: %s", e)
        return None


def upsert_conversation(
    thread_id: str,
    channel: str | None = None,
    status: str | None = None,
    intent: str | None = None,
    category: str | None = None,
    summary: str | None = None,
    closed: bool | None = None,
    metadata: dict | None = None,
) -> None:
    """
    Actualiza la conversación ACTIVA (o crea una nueva).

    Conserva 'agendado' en la sesión activa y aplica los demás cambios.
    Sin status explícito, conserva el actual o usa 'open' al insertar.
    closed=True registra el cierre en closed_at.
    """
    try:
        thread_id = normalize_thread_id(thread_id)
        meta = metadata or {}
        meta["updated_at"] = _now()
        if closed:
            meta["closed_at"] = _now()

        # Bandera "la categoría nueva es específica" (≠ 'otro'/'consulta_general')
        category_is_specific = (
            category is not None
            and category not in ("otro", "consulta_general")
        )

        with _get_engine().connect() as conn:
            updated = conn.execute(
                text("""
                UPDATE conversations SET
                    channel = CASE
                        WHEN channel IS NULL
                          OR channel IN ('desconocido','sin_canal')
                        THEN COALESCE(:channel, channel)
                        ELSE channel
                    END,
                    status = CASE
                        WHEN status = 'agendado' THEN status
                        ELSE COALESCE(:status, status)
                    END,
                    intent_first = COALESCE(intent_first, :intent),
                    category = CASE
                        WHEN category IS NULL
                          OR category IN ('otro','consulta_general')
                          OR :category_is_specific
                        THEN COALESCE(:category, category)
                        ELSE category
                    END,
                    summary = COALESCE(:summary, summary),
                    metadata = COALESCE(metadata, '{}'::jsonb)
                               || CAST(:metadata_json AS jsonb),
                    updated_at = now(),
                    closed_at = CASE WHEN :closed THEN now() ELSE closed_at END
                WHERE id = (
                    SELECT c.id FROM conversations c
                    WHERE c.thread_id = :thread_id AND c.closed_at IS NULL
                    ORDER BY c.created_at DESC LIMIT 1
                )
                """),
                {
                    "thread_id": thread_id,
                    "channel": _safe(channel),
                    "status": _safe(status),
                    "intent": _safe(intent),
                    "category": _safe(category),
                    "category_is_specific": category_is_specific,
                    "summary": _safe(summary),
                    "metadata_json": json.dumps(meta, ensure_ascii=False),
                    "closed": bool(closed),
                },
            )

            # Sin sesión activa → crear una nueva
            if updated.rowcount == 0:
                conn.execute(
                    text("""
                    INSERT INTO conversations
                        (thread_id, channel, status, intent_first, category,
                         summary, metadata, created_at, updated_at, closed_at)
                    VALUES (:thread_id, :channel,
                            COALESCE(:status, 'open'),
                            :intent, :category,
                            :summary, CAST(:metadata_json AS jsonb),
                            now(), now(), CASE WHEN :closed THEN now() END)
                    """),
                    {
                        "thread_id": thread_id,
                        "channel": _safe(channel),
                        "status": _safe(status),
                        "intent": _safe(intent),
                        "category": _safe(category),
                        "summary": _safe(summary),
                        "metadata_json": json.dumps(meta, ensure_ascii=False),
                        "closed": bool(closed),
                    },
                )

            conn.commit()
    except Exception as e:
        logger.exception("[db] upsert_conversation falló: %s", e)


# ---------------------------------------------------------------------------
# MESSAGES
# ---------------------------------------------------------------------------
def insert_message(
    thread_id: str,
    role: str,
    content: str,
    route: str | None = None,
    sentiment: str | None = None,
    urgency: str | None = None,
    intent: str | None = None,
    category: str | None = None,
) -> None:
    try:
        thread_id = normalize_thread_id(thread_id)
        with _get_engine().connect() as conn:
            result = conn.execute(
                text(f"""
                INSERT INTO messages
                    (conversation_id, thread_id, role, content, route,
                     sentiment, urgency, intent, category, created_at)
                SELECT
                    ({_CONV_ID_SQL}),
                    :thread_id, :role, :content, :route, :sentiment,
                    :urgency, :intent, :category, now()
                """),
                {
                    "thread_id": thread_id,
                    "role": role,
                    "content": _safe(content),
                    "route": route,
                    "sentiment": _safe(sentiment),
                    "urgency": _safe(urgency),
                    "intent": _safe(intent),
                    "category": _safe(category),
                },
            )
            if result.rowcount == 0:
                logger.warning(
                    "[db] insert_message: NO hay conversación para thread_id=%r.",
                    thread_id,
                )
            conn.commit()
    except Exception as e:
        logger.exception("[db] insert_message falló: %s", e)


# ---------------------------------------------------------------------------
# LEADS / INTAKE
# ---------------------------------------------------------------------------
def upsert_lead(
    thread_id: str,
    intake_respuestas: dict,
    category: str | None = None,
    completed: bool = False,
    notificar_crm: bool = True,
) -> None:
    try:
        thread_id = normalize_thread_id(thread_id)
        r = intake_respuestas or {}
        meta = {}
        if completed:
            meta["completed_at"] = _now()

        consent = r.get("consentimiento_datos")
        consent_bool = consent if isinstance(consent, bool) else None

        with _get_engine().connect() as conn:
            prev = conn.execute(
                text("SELECT completed_at, conversation_id FROM leads "
                     "WHERE thread_id = :thread_id"),
                {"thread_id": thread_id},
            ).fetchone()

            sesion = conn.execute(
                text("SELECT id FROM conversations "
                     "WHERE thread_id = :thread_id AND closed_at IS NULL "
                     "ORDER BY created_at DESC LIMIT 1"),
                {"thread_id": thread_id},
            ).fetchone()

            nuevo_ciclo = (
                prev is not None
                and prev.completed_at is not None
                and sesion is not None
                and prev.conversation_id != sesion[0]
            )
            ya_notificado = (
                prev is not None
                and prev.completed_at is not None
                and not nuevo_ciclo
            )

            conn.execute(
                text(f"""
                INSERT INTO leads
                    (conversation_id, thread_id, nombre, email, telefono,
                     situacion, etapa_proceso, categoria, consentimiento,
                     completed_at, metadata)
                SELECT
                    ({_CONV_ID_SQL}),
                    :thread_id, :nombre, :email, :telefono, :situacion,
                    :etapa, :categoria, :consentimiento,
                    CASE WHEN :completed THEN now() ELSE NULL END,
                    CAST(:metadata_json AS jsonb)
                ON CONFLICT (thread_id) DO UPDATE SET
                    nombre = COALESCE(:nombre, leads.nombre),
                    email = COALESCE(:email, leads.email),
                    telefono = COALESCE(:telefono, leads.telefono),
                    situacion = COALESCE(:situacion, leads.situacion),
                    etapa_proceso = COALESCE(:etapa, leads.etapa_proceso),
                    categoria = COALESCE(:categoria, leads.categoria),
                    consentimiento = COALESCE(:consentimiento, leads.consentimiento),
                    completed_at = CASE
                        WHEN :completed
                             AND (leads.completed_at IS NULL OR :nuevo_ciclo)
                        THEN now()
                        WHEN :nuevo_ciclo THEN NULL
                        ELSE leads.completed_at
                    END,
                    metadata = CASE WHEN :nuevo_ciclo THEN
                            COALESCE(leads.metadata, '{{}}'::jsonb)
                            || jsonb_build_object('casos_anteriores',
                                 COALESCE(leads.metadata->'casos_anteriores',
                                          '[]'::jsonb)
                                 || jsonb_build_array(jsonb_build_object(
                                      'situacion', leads.situacion,
                                      'categoria', leads.categoria,
                                      'completed_at', leads.completed_at)))
                        ELSE COALESCE(leads.metadata, '{{}}'::jsonb)
                        END
                        || CAST(:metadata_json AS jsonb)
                """),
                {
                    "thread_id": thread_id,
                    "nombre": _safe(r.get("nombre")),
                    "email": _safe(r.get("email")),
                    "telefono": _safe(r.get("telefono")),
                    "situacion": _safe(r.get("situacion_actual")),
                    "etapa": _safe(r.get("etapa_proceso")),
                    "categoria": _safe(category),
                    "consentimiento": consent_bool,
                    "completed": completed,
                    "nuevo_ciclo": nuevo_ciclo,
                    "metadata_json": json.dumps(meta, ensure_ascii=False),
                },
            )
            conn.commit()

        if completed and not ya_notificado:
            if notificar_crm:
                from integrations.whatsapp.notify import notify_new_lead
                notify_new_lead({
                    "nombre": r.get("nombre"),
                    "telefono": r.get("telefono"),
                    "email": r.get("email"),
                    "categoria": category,
                    "situacion": r.get("situacion_actual"),
                    "etapa_proceso": r.get("etapa_proceso"),
                })

                insert_escalation(
                    thread_id=thread_id,
                    summary="Cliente completó la ficha y está considerando "
                            "agendar o hablar con la abogada.",
                    motivo="ficha_completada",
                    notificar=False,
                )

    except Exception as e:
        logger.exception("[db] upsert_lead falló: %s", e)


# ---------------------------------------------------------------------------
# ESCALACIONES
# ---------------------------------------------------------------------------
def insert_escalation(
    thread_id: str,
    summary: str | None = None,
    motivo: str = "hablar_abogada",
    notificar: bool = True,
) -> bool:
    try:
        thread_id = normalize_thread_id(thread_id)
        motivo = motivo or "hablar_abogada"

        with _get_engine().connect() as conn:
            row = conn.execute(
                text(f"""
                INSERT INTO escalations
                    (conversation_id, thread_id, lead_id, summary, motivo,
                     notificado_whatsapp, created_at)
                SELECT
                    ({_CONV_ID_SQL}),
                    :thread_id,
                    (SELECT l.id FROM leads l
                     WHERE l.thread_id = :thread_id
                     ORDER BY l.created_at DESC LIMIT 1),
                    :summary, :motivo, FALSE, now()
                ON CONFLICT (conversation_id, motivo)
                    WHERE conversation_id IS NOT NULL
                DO UPDATE SET
                    summary = COALESCE(:summary, escalations.summary)
                RETURNING id, notificado_whatsapp
                """),
                {
                    "thread_id": thread_id,
                    "summary": _safe(summary),
                    "motivo": motivo,
                },
            ).fetchone()
            conn.commit()

        esc_id = row[0] if row else None
        ya_notificado = bool(row[1]) if row else False

        if not notificar or ya_notificado:
            return True

        try:
            with _get_engine().connect() as conn:
                r = conn.execute(
                    text("SELECT telefono FROM leads WHERE thread_id = :tid"),
                    {"tid": thread_id},
                ).fetchone()
            telefono = r[0] if r else None
        except Exception:
            telefono = None

        from integrations.whatsapp.notify import notify_escalation
        ok = notify_escalation(
            thread_id=thread_id,
            summary=summary or "",
            telefono=telefono,
            motivo=motivo,
        )
        if ok and esc_id is not None:
            with _get_engine().connect() as conn:
                conn.execute(
                    text("UPDATE escalations SET notificado_whatsapp = true "
                         "WHERE id = :id"),
                    {"id": esc_id},
                )
                conn.commit()
        return ok
    except Exception as e:
        logger.exception("[db] insert_escalation falló: %s", e)
        return False


# ---------------------------------------------------------------------------
# BOOKINGS / AGENDA
# ---------------------------------------------------------------------------
@contextmanager
def booking_confirmation(thread_id: str):
    """Serializa las confirmaciones del hilo hasta guardar la cita."""
    with _get_engine().begin() as conn:
        conn.execute(
            text("""
                SELECT pg_advisory_xact_lock(
                    hashtextextended(:lock_key, 0)
                )
            """),
            {"lock_key": f"booking:{normalize_thread_id(thread_id)}"},
        )
        yield conn


def get_booking_for_confirmation(
    conn: Connection,
    thread_id: str,
    inicio_elegido: datetime,
) -> dict | None:
    """Prioriza la misma hora y luego la cita futura más próxima.

    Filtra por bookings.status = 'confirmed' (fuente de verdad), no por
    cancelled_at IS NULL. Así una cita con status 'no_show' o 'completed'
    tampoco se considera vigente, aunque no tenga cancelled_at.
    """
    booking = conn.execute(
        text("""
            SELECT b.id, b.evento_id, b.inicio_cita,
                   b.hora_fin, b.modalidad, b.meet_link, b.html_link
            FROM bookings b
            CROSS JOIN (
                SELECT CAST(:inicio_elegido AS timestamptz) AS inicio
            ) elegido
            WHERE b.thread_id = :tid
              AND b.status = 'confirmed'
              AND (
                  b.inicio_cita > now()
                  OR (
                      b.inicio_cita = elegido.inicio
                      AND b.created_at >= now() - interval '10 minutes'
                  )
              )
            ORDER BY CASE WHEN b.inicio_cita = elegido.inicio THEN 0 ELSE 1 END,
                     b.inicio_cita, b.id
            LIMIT 1
        """),
        {
            "tid": normalize_thread_id(thread_id),
            "inicio_elegido": inicio_elegido,
        },
    ).mappings().first()
    return dict(booking) if booking is not None else None


def get_last_booking_id(conn: Connection, thread_id: str) -> str | None:
    """Identifica el último booking persistido, de cualquier status.

    Se usa para generar un evento_id estable cuando el usuario cambia de
    horario antes de persistir. No filtra por status porque el hash necesita
    estabilidad frente a cancelaciones y reagendamientos previos.
    """
    row = conn.execute(
        text("""
            SELECT id
            FROM bookings
            WHERE thread_id = :tid
            ORDER BY created_at DESC NULLS LAST, id DESC
            LIMIT 1
        """),
        {"tid": normalize_thread_id(thread_id)},
    ).fetchone()
    return str(row[0]) if row is not None else None


def persist_booking(conn: Connection, thread_id: str, booking: dict) -> None:
    """Guarda el evento confirmado dentro de la transacción del llamador.

    Si el evento_id ya existe con status 'cancelled', lo "revive" a
    'confirmed' y limpia cancelled_at. Esto cubre el caso de reagendar
    sobre el mismo evento_id tras una cancelación previa.
    """
    b = booking
    evento_id = _safe(b.get("evento_id"))
    if not evento_id:
        raise ValueError("La cita requiere un evento_id")

    conn.execute(
        text(f"""
            INSERT INTO bookings
                (conversation_id, thread_id, lead_id, evento_id, fecha,
                 hora_inicio, hora_fin, modalidad, meet_link, html_link,
                 cliente_nombre, cliente_email, inicio_cita,
                 status, cancelled_at, created_at)
            SELECT
                ({_CONV_ID_SQL}),
                :thread_id,
                (SELECT l.id FROM leads l
                 WHERE l.thread_id = :thread_id
                 ORDER BY l.created_at DESC LIMIT 1),
                :evento_id, :fecha, :hora_inicio, :hora_fin, :modalidad,
                :meet_link, :html_link, :cliente_nombre, :cliente_email,
                CAST(:inicio_cita AS timestamptz),
                'confirmed', NULL, now()
            ON CONFLICT (evento_id) DO UPDATE SET
                fecha = EXCLUDED.fecha,
                hora_inicio = EXCLUDED.hora_inicio,
                hora_fin = EXCLUDED.hora_fin,
                modalidad = EXCLUDED.modalidad,
                meet_link = EXCLUDED.meet_link,
                html_link = EXCLUDED.html_link,
                cliente_nombre = COALESCE(EXCLUDED.cliente_nombre, bookings.cliente_nombre),
                cliente_email = COALESCE(EXCLUDED.cliente_email, bookings.cliente_email),
                inicio_cita = COALESCE(EXCLUDED.inicio_cita, bookings.inicio_cita),
                lead_id = COALESCE(bookings.lead_id, EXCLUDED.lead_id),
                status = 'confirmed',
                cancelled_at = NULL
        """),
        {
            "thread_id": normalize_thread_id(thread_id),
            "evento_id": evento_id,
            "fecha": _safe(b.get("fecha")),
            "hora_inicio": _safe(b.get("hora_start") or b.get("hora_inicio")),
            "hora_fin": _safe(b.get("hora_end") or b.get("hora_fin")),
            "modalidad": _safe(b.get("modalidad_label") or b.get("modalidad")),
            "meet_link": _safe(b.get("meet_link")),
            "html_link": _safe(b.get("html_link")),
            "cliente_nombre": _safe(b.get("cliente_nombre")),
            "cliente_email": _safe(b.get("cliente_email")),
            "inicio_cita": b.get("inicio_cita"),
        },
    )


def mark_booking_conversion(conn: Connection, evento_id: str) -> None:
    """Marca conversations.status='agendado' si el booking está confirmado.

    Filtra por b.status='confirmed' para no marcar conversión sobre citas
    canceladas o futuras completadas.
    """
    conn.execute(
        text("""
            UPDATE conversations c
            SET status = 'agendado', updated_at = now()
            FROM bookings b
            WHERE b.evento_id = :evento_id
              AND b.conversation_id = c.id
              AND b.status = 'confirmed'
              AND c.status IS DISTINCT FROM 'agendado'
        """),
        {"evento_id": evento_id},
    )


# ---------------------------------------------------------------------------
# CANCELACIONES (Fix E)
# ---------------------------------------------------------------------------
def _cancel_booking_in_tx(conn: Connection, evento_id: str) -> bool:
    """Marca la cita como cancelada dentro de la transacción del llamador.

    Devuelve True si había una cita vigente que fue cancelada, False si
    no existía o ya no estaba en estado 'confirmed'.
    """
    row = conn.execute(
        text("""
            UPDATE bookings
            SET status = 'cancelled',
                cancelled_at = now()
            WHERE evento_id = :eid
              AND status = 'confirmed'
            RETURNING id
        """),
        {"eid": evento_id},
    ).fetchone()
    return row is not None


def _reabrir_conversacion_si_no_quedan_citas(conn: Connection, thread_id: str) -> None:
    """Vuelve conversations.status a 'open' si no quedan citas vigentes.

    Opción 1 (recomendada): el lead sigue vivo para follow-up.
    Solo toca la conversación activa (closed_at IS NULL).
    """
    conv = conn.execute(
        text("""
            SELECT id FROM conversations
            WHERE thread_id = :tid AND closed_at IS NULL
            ORDER BY created_at DESC LIMIT 1
        """),
        {"tid": normalize_thread_id(thread_id)},
    ).fetchone()
    if conv is None:
        return

    conv_id = str(conv[0])
    remaining = conn.execute(
        text("""
            SELECT 1 FROM bookings
            WHERE conversation_id = :cid
              AND status = 'confirmed'
              AND inicio_cita > now()
            LIMIT 1
        """),
        {"cid": conv_id},
    ).fetchone()

    if remaining is None:
        conn.execute(
            text("""
                UPDATE conversations
                SET status = 'open',
                    updated_at = now()
                WHERE id = :cid
                  AND status = 'agendado'
            """),
            {"cid": conv_id},
        )


def cancel_booking(thread_id: str, evento_id: str) -> bool:
    """Cancela el evento en Google Calendar y luego marca la BD.

    Orden: Calendar primero, BD después. Si Calendar falla, la cita
    permanece viva en BD para poder reintentar.

    Si era la última cita vigente del hilo, vuelve conversations.status
    a 'open' (Opción 1 recomendada).

    Returns:
        True si el booking existía y fue marcado como cancelado.
    """
    from tools.google_calendar import cancelar_evento

    if not cancelar_evento(evento_id):
        logger.warning(
            "[booking] no se canceló evento %s en Calendar; BD se mantiene intacta",
            evento_id,
        )
        return False

    try:
        with _get_engine().begin() as conn:
            cancelado = _cancel_booking_in_tx(conn, evento_id)
            if cancelado:
                _reabrir_conversacion_si_no_quedan_citas(conn, thread_id)
            return cancelado
    except Exception:
        logger.exception("[db] cancel_booking falló para evento %s", evento_id)
        return False


def cancelar_bookings_duplicados(thread_id: str, evento_id_actual: str) -> None:
    """Cancela otras citas confirmadas del mismo thread.

    Cubre el caso heredado: si por alguna vía se crea un evento nuevo
    mientras otro booking confirmado sigue vivo, el anterior se anula en
    Calendar y BD.
    """
    from tools.google_calendar import cancelar_evento

    try:
        with _get_engine().connect() as conn:
            rows = conn.execute(
                text("""
                    SELECT evento_id
                    FROM bookings
                    WHERE thread_id = :tid
                      AND status = 'confirmed'
                      AND evento_id <> :eid
                """),
                {
                    "tid": normalize_thread_id(thread_id),
                    "eid": evento_id_actual,
                },
            ).fetchall()
            conn.commit()
    except Exception:
        logger.exception("[db] cancelar_bookings_duplicados: fallo al buscar duplicados")
        return

    if not rows:
        return

    for (evento_id,) in rows:
        if cancelar_evento(evento_id):
            try:
                with _get_engine().begin() as conn:
                    _cancel_booking_in_tx(conn, evento_id)
            except Exception:
                logger.exception(
                    "[db] no se pudo marcar cancelled duplicado %s", evento_id
                )

    # Si al limpiar duplicados no queda ninguna cita vigente, reabrir conversación.
    try:
        with _get_engine().begin() as conn:
            _reabrir_conversacion_si_no_quedan_citas(conn, thread_id)
    except Exception:
        logger.exception("[db] fallo reabrir conversación tras limpiar duplicados")


def notify_persisted_booking(thread_id: str, booking: dict) -> None:
    """Vincula el lead si se creó después y reclama la notificación."""
    evento_id = _safe(booking.get("evento_id"))

    try:
        with _get_engine().begin() as conn:
            conn.execute(
                text("""
                    UPDATE bookings b
                    SET lead_id = (
                        SELECT l.id
                        FROM leads l
                        WHERE l.thread_id = :thread_id
                        ORDER BY l.created_at DESC LIMIT 1
                    )
                    WHERE b.evento_id = :evento_id AND b.lead_id IS NULL
                """),
                {
                    "thread_id": normalize_thread_id(thread_id),
                    "evento_id": evento_id,
                },
            )
            claim = conn.execute(
                text("""
                    UPDATE bookings
                    SET notificado_whatsapp = true
                    WHERE evento_id = :eid
                      AND notificado_whatsapp = false
                      AND status = 'confirmed'
                    RETURNING id
                """),
                {"eid": evento_id},
            ).fetchone()

        if claim is None:
            return

        try:
            from integrations.whatsapp.notify import notify_booking

            enviado = notify_booking(booking)
        except Exception:
            logger.exception("[db] notificación de booking falló")
            enviado = False

        if not enviado:
            with _get_engine().begin() as conn:
                conn.execute(
                    text("""
                        UPDATE bookings
                        SET notificado_whatsapp = false
                        WHERE evento_id = :eid
                    """),
                    {"eid": evento_id},
                )
    except Exception:
        logger.exception("[db] notify_persisted_booking falló")


def insert_booking(thread_id: str, booking: dict) -> None:
    """Mantiene la interfaz best-effort para los llamadores existentes."""
    try:
        with _get_engine().begin() as conn:
            persist_booking(conn, thread_id, booking)
    except Exception:
        logger.exception("[db] insert_booking falló")
        return

    notify_persisted_booking(thread_id, booking)

    # Fix E: si quedó alguna cita previa confirmada del mismo thread,
    # anularla (vía heredada).
    cancelar_bookings_duplicados(thread_id, booking.get("evento_id", ""))
