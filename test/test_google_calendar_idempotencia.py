"""Tests para la idempotencia de Google Calendar (Fix E)."""
from datetime import datetime
from unittest.mock import MagicMock, patch

from tools.google_calendar import _a_evento, consultar_evento_asesoria, crear_evento_asesoria, reagendar_evento


def test_crear_evento_inyecta_evento_id_existente():
    """crear_evento_asesoria con evento_id fuerza body['id']."""
    from tools.google_calendar import LeadCalendar

    lead = LeadCalendar(
        nombre="Juan Pérez",
        email="juan@test.com",
        modalidad="online",
    )

    with patch("tools.google_calendar._api_resource") as mock_api:
        mock_events = MagicMock()
        mock_api.return_value.events.return_value = mock_events
        mock_events.insert.return_value.execute.return_value = {
            "id": "evt_reutilizado",
            "htmlLink": "https://calendar.google.com/evt_reutilizado",
            "start": {"dateTime": "2026-12-25T10:00:00-03:00"},
            "end": {"dateTime": "2026-12-25T10:30:00-03:00"},
            "conferenceData": {
                "entryPoints": [{"entryPointType": "video", "uri": "https://meet.google.com/abc"}]
            },
        }

        inicio = datetime(2026, 12, 25, 10, 0)
        evento = crear_evento_asesoria(lead, inicio, evento_id="evt_reutilizado")

        body = mock_events.insert.call_args.kwargs["body"]
        assert body["id"] == "evt_reutilizado"
        assert evento.evento_id == "evt_reutilizado"


def test_reagendar_incluye_conference_data_version():
    """reagendar_evento envía conferenceDataVersion=1."""
    with patch("tools.google_calendar._api_resource") as mock_api:
        mock_events = MagicMock()
        mock_api.return_value.events.return_value = mock_events
        mock_events.patch.return_value.execute.return_value = {
            "id": "evt_123",
            "htmlLink": "https://calendar.google.com/evt_123",
            "start": {"dateTime": "2026-12-25T11:00:00-03:00"},
            "end": {"dateTime": "2026-12-25T11:30:00-03:00"},
            "conferenceData": {"createRequest": {"requestId": "req_123"}},
        }

        reagendar_evento("evt_123", datetime(2026, 12, 25, 11, 0))

        kwargs = mock_events.patch.call_args.kwargs
        assert kwargs["conferenceDataVersion"] == 1
        assert kwargs["sendUpdates"] == "all"


def test_consultar_evento_permite_ausente_en_404():
    """consultar_evento_asesoria retorna None en 404 cuando se permite."""
    from googleapiclient.errors import HttpError

    fake_resp = MagicMock()
    fake_resp.status = 404
    fake_resp.reason = "Not Found"

    with patch("tools.google_calendar._api_resource") as mock_api:
        mock_events = MagicMock()
        mock_api.return_value.events.return_value = mock_events
        mock_events.get.side_effect = HttpError(fake_resp, b"not found")

        result = consultar_evento_asesoria("evt_missing", permitir_ausente=True)
        assert result is None


def test_a_evento_detecta_conferencia_en_preparacion():
    """_a_evento etiqueta online cuando conferenceData está en createRequest."""
    event = {
        "id": "evt_123",
        "htmlLink": "https://calendar.google.com/evt_123",
        "start": {"dateTime": "2026-12-25T10:00:00-03:00"},
        "end": {"dateTime": "2026-12-25T10:30:00-03:00"},
        "conferenceData": {"createRequest": {"requestId": "req_123"}},
    }

    evento = _a_evento(event)
    assert evento.modalidad_label == "💻 Online (Google Meet)"
