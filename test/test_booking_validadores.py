"""test/test_booking_validadores.py — Tests del Fix F.

Verifica que los validadores semánticos de nombre/email rechazan la basura
observada en producción ("Me Interesa", "Deudora De Pensión De", gmil.com)
sin romper nombres y correos legítimos.

Los casos marcados con # INCIDENTE provienen de filas reales de bookings
detectadas en el análisis de datos.
"""
import pytest

from graph.booking.nodes import (
    _precargar_desde_intake,
    _v_email,
    _v_modalidad,
    _v_nombre,
)


# ---------------------------------------------------------------------------
# _v_nombre — rechaza basura observada en producción
# ---------------------------------------------------------------------------
class TestNombreRechazaFrases:
    @pytest.mark.parametrize("entrada", [
        "Me Interesa",              # INCIDENTE: booking 8d4d90b5
        "me interesa",
        "Deudora De Pensión De",    # INCIDENTE: bookings d01f3923 / dd80073a
        "deudora de pension de alimentos",
        "Quiero Agendar",
        "necesito un abogado",
        "mi hijo tiene demanda",
        "consulta sobre embargo",
        "ayuda con el apremio",
        "Sí",
        "Ok",
        "Dale",
        "Gracias",
        "Perfecto",
        "Hola",
    ])
    def test_rechaza_no_nombre(self, entrada):
        valor, err = _v_nombre(entrada)
        assert valor is None, f"'{entrada}' paso como nombre: {valor}"
        assert err is not None

    @pytest.mark.parametrize("entrada", ["", "   ", "\n"])
    def test_rechaza_vacios(self, entrada):
        valor, err = _v_nombre(entrada)
        assert valor is None
        assert err is not None

    @pytest.mark.parametrize("entrada", [
        "J",                        # una sola letra
        "María",                    # un solo nombre (se pide apellido también)
        "JP Gonzalez Fernandez Soto Riquelme Bravo Tapia",  # frase larga
        "Juan pppppppppppppppppppppppppp Pérez",            # palabra > 25 chars
    ])
    def test_rechaza_forma_invalida(self, entrada):
        valor, err = _v_nombre(entrada)
        assert valor is None
        assert err is not None


# ---------------------------------------------------------------------------
# _v_nombre — acepta nombres legítimos
# ---------------------------------------------------------------------------
class TestNombreAceptaLegitimos:
    @pytest.mark.parametrize("entrada", [
        "Juan Pérez",
        "María González",
        "Ana María Soto",
        "José María De La Cruz",        # 'De' no es keyword basura
        "Francisco Fernández Béas",
        "Thyare Yusari Ulloa Mena",
        "jesús adonis amaro",           # minúsculas → se capitalizan
    ])
    def test_acepta_nombre(self, entrada):
        valor, err = _v_nombre(entrada)
        assert err is None, f"'{entrada}' rechazado: {err}"
        assert valor is not None
        assert valor == " ".join(p.capitalize() for p in entrada.split())

    def test_normaliza_capitalizacion(self):
        valor, err = _v_nombre("jUAN pÉREZ")
        assert err is None
        assert valor == "Juan Pérez"


# ---------------------------------------------------------------------------
# _v_email — typo de dominio y formatos
# ---------------------------------------------------------------------------
class TestEmail:
    @pytest.mark.parametrize("dominio_malo", [
        "gmil.com",        # INCIDENTE: booking 84863719 (jesusadonis33@gmil.com)
        "gmal.com",
        "hotmial.com",
        "outlok.com",
        "yaho.com",
    ])
    def test_rechaza_typo_dominio_con_sugerencia(self, dominio_malo):
        valor, err = _v_email(f"usuario@{dominio_malo}")
        assert valor is None
        assert err is not None
        assert "quiso decir" in err.lower() or "confirme" in err.lower()

    @pytest.mark.parametrize("entrada", [
        "usuario@gmail.com",
        "juan.perez@hotmail.com",
        "test.user@outlook.cl",
        "francisco.fernandez_v@mail.udp.cl",
        "persona@estudio-manzzo.cl",      # dominio no listado pasa si es válido
    ])
    def test_acepta_correo_legitimo(self, entrada):
        valor, err = _v_email(entrada)
        assert err is None, f"'{entrada}' rechazado: {err}"
        assert valor == entrada.lower().replace(" ", "")

    @pytest.mark.parametrize("entrada", [
        "no-es-un-correo",
        "sin@dominio",
        "juan arroba gmail punto com",   # dictado: lo convierte el planner, no el regex
        "@gmail.com",
        "usuario@",
    ])
    def test_rechaza_formato_invalido(self, entrada):
        valor, err = _v_email(entrada)
        assert valor is None
        assert err is not None

    def test_normaliza_mayusculas_y_espacios(self):
        valor, err = _v_email("  Juan.Perez@Gmail.COM ")
        assert err is None
        assert valor == "juan.perez@gmail.com"


# ---------------------------------------------------------------------------
# _v_modalidad — regresión rápida (no es Fix F pero vive en el mismo archivo)
# ---------------------------------------------------------------------------
class TestModalidad:
    @pytest.mark.parametrize("entrada", ["1", "online", "Online", "meet", "videollamada"])
    def test_online(self, entrada):
        valor, err = _v_modalidad(entrada)
        assert valor == "online" and err is None

    @pytest.mark.parametrize("entrada", ["2", "presencial", "Presencial", "oficina"])
    def test_presencial(self, entrada):
        valor, err = _v_modalidad(entrada)
        assert valor == "presencial" and err is None

    def test_rechaza_ambiguo(self):
        valor, err = _v_modalidad("como sea")
        assert valor is None and err is not None


# ---------------------------------------------------------------------------
# Integración: precarga desde intake no debe arrastrar basura
# ---------------------------------------------------------------------------
class TestPrecargaDesdeIntake:
    def test_precarga_salta_nombre_basura(self):
        state = {"intake_respuestas": {
            "nombre": "Deudora De Pensión De",       # INCIDENTE d01f3923
            "email": "pilar.toledo.vivar1@gmail.com",
        }}
        out = _precargar_desde_intake(state)
        assert "lead_nombre" not in out               # bloqueado por validador
        assert out.get("lead_email") == "pilar.toledo.vivar1@gmail.com"

    def test_precarga_salta_email_con_typo(self):
        state = {"intake_respuestas": {
            "nombre": "Jesus Amaro",
            "email": "jesusadonis33@gmil.com",        # INCIDENTE 84863719
        }}
        out = _precargar_desde_intake(state)
        assert out.get("lead_nombre") == "Jesus Amaro"
        assert "lead_email" not in out                # bloqueado por validador

    def test_precarga_acepta_datos_buenos(self):
        state = {"intake_respuestas": {
            "nombre": "Juan Pérez",
            "email": "juan@gmail.com",
        }}
        out = _precargar_desde_intake(state)
        assert out.get("lead_nombre") == "Juan Pérez"
        assert out.get("lead_email") == "juan@gmail.com"


# ---------------------------------------------------------------------------
# Contrato Pydantic (Paso 2 del Fix F)
# ---------------------------------------------------------------------------
class TestContratoBookingDecision:
    def test_nombre_tiene_restriccion_semantica(self):
        from graph.booking.contracts import BookingDecision
        field = BookingDecision.model_fields["nombre"]
        desc = (field.description or "").lower()
        assert "jamás" in desc or "nunca" in desc
        assert "nombre propio" in desc

    def test_email_tiene_restriccion_de_formato(self):
        from graph.booking.contracts import BookingDecision
        field = BookingDecision.model_fields["email"]
        desc = (field.description or "").lower()
        assert "@" in desc or "arroba" in desc or "dominio" in desc
