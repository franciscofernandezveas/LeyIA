"""test/test_parent_hidratacion.py — v23: capa semántica de identidad.

Lo que se testea aquí es el CONTRATO de decisión: _extraer_nombre /
_candidato_es_nombre / _hidratar_contacto / _contacto_confiable.

La regex _NOMBRE_RE NO se testea como filtro: en v23 es el disparador,
captura a propósito más de lo necesario y _segmentar_nombre +
_candidato_es_nombre deciden después.
"""

import pytest
from langchain_core.messages import HumanMessage

from graph.nodes import (
    _candidato_es_nombre,
    _contacto_confiable,
    _extraer_nombre,
    _extraer_nombre_con_origen,
    _hidratar_contacto,
    _precaptura_contacto,
)


# ---------------------------------------------------------------------------
# 1. Extractor completo: regex + segmentación + validación semántica
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("frase,esperado", [
    # Presentaciones reales: deben capturarse
    ("Soy Claudio Martínez", "Claudio Martínez"),
    ("Mi nombre es Graciela Toledo Vivar", "Graciela Toledo Vivar"),
    ("Me llamo Francisco Fernández", "Francisco Fernández"),
    ("Hola, soy María José Pérez Soto", "María José Pérez Soto"),

    # Guardia anti-sobrebloqueo: apellidos que contienen raíces prohibidas
    ("Soy María Paredes", "María Paredes"),          # Paredes ≠ pareja
    ("Soy Sergio Concha Vega", "Sergio Concha Vega"),
    ("Soy Alejandro Marchant", "Alejandro Marchant"), # "mar" interno ok

    # Apellidos compuestos con partículas
    ("Soy María de los Ángeles Pérez", "María de los Ángeles Pérez"),
    ("Mi nombre es Juan de Dios Pérez", "Juan de Dios Pérez"),

    # Corte en verbo de relato: nombre real + continuación
    ("Soy Francisco Fernández tengo una consulta", "Francisco Fernández"),
    ("Soy Juan Pérez porque necesito ayuda", "Juan Pérez"),
    ("Soy Daniela Ramos, necesito ayuda", "Daniela Ramos"),

    # "soy" como verbo/adjetivo chileno: NO es presentación
    ("Soy deudor de pensión de alimentos", None),
    ("Soy papá de un niño de 5 años", None),
    ("Soy independiente con boleta de honorarios", None),
    ("Soy cesante desde marzo", None),
    ("Soy de Viña del Mar", None),
    ("Soy de Puerto Montt", None),
    ("Soy imputado en una causa por lesiones", None),
    ("Soy víctima de violencia intrafamiliar", None),
    ("Soy nuevo en esto, no cacho nada", None),
    ("Soy estudiante universitario", None),
    ("Soy funcionario público", None),
    ("Soy menor de edad", None),
    ("Soy la parte demandada", None),
    ("Soy quien debe la pensión", None),

    # "me llamo" como phrasal verb / intención de contacto
    ("Me llamó la atención que no me hayan notificado", None),
    ("Me llamo para una consulta", None),

    # Un solo token: jamás por regex (eso es responsabilidad del wizard)
    ("Soy Juan", None),
])
def test_extraer_nombre(frase: str, esperado: str | None):
    assert _extraer_nombre(frase) == esperado


# ---------------------------------------------------------------------------
# 2. Guardia del disparador: la regex PUEDE capturar de más (por diseño),
#    pero la decisión final siempre vive en _extraer_nombre.
# ---------------------------------------------------------------------------
def test_regex_es_solo_disparador_no_filtro():
    from graph.nodes import _NOMBRE_RE
    m = _NOMBRE_RE.search("Soy deudor de pensión de alimentos")
    assert m is not None                       # captura cruda intencional
    assert _extraer_nombre(m.string) is None   # la capa semántica decide


# ---------------------------------------------------------------------------
# 3. Procedencia: el origen define la confianza
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("frase,origen", [
    ("Mi nombre es Graciela Toledo", "mi_nombre_es"),
    ("Me llamo Francisco Fernández", "me_llamo"),
    ("Soy Claudio Martínez", "soy"),
])
def test_extraer_nombre_con_origen(frase: str, origen: str):
    hit = _extraer_nombre_con_origen(frase)
    assert hit is not None and hit[1] == origen


@pytest.mark.parametrize("contacto,esperado", [
    # origen explícito de alta confianza → booking puede hacer skip
    ({"nombre": "Claudio Martínez", "nombre_origen": "mi_nombre_es"}, "Claudio Martínez"),
    ({"nombre": "Claudio Martínez", "nombre_origen": "wizard_directo"}, "Claudio Martínez"),
    # confirmado por el cliente aunque venga de "soy"
    ({"nombre": "Claudio Martínez", "nombre_origen": "soy",
      "nombre_confirmado": True}, "Claudio Martínez"),
    # origen sospechoso o ausente → repreguntar (precisión > cobertura)
    ({"nombre": "Claudio Martínez", "nombre_origen": "soy"}, None),
    ({"nombre": "Claudio Martínez", "nombre_origen": "me_llamo"}, None),
    ({"nombre": "Claudio Martínez"}, None),
    # valor contaminado → jamás confiable
    ({"nombre": "Deudor De Pension", "nombre_origen": "mi_nombre_es"}, None),
])
def test_contacto_confiable(contacto: dict, esperado: str | None):
    st = {"contacto": contacto, "lead_nombre": contacto.get("nombre")}
    assert _contacto_confiable(st) == esperado


# ---------------------------------------------------------------------------
# 4. Hidratación: legado contaminado no se propaga; historial con "soy"
#    adjetivo no mancha; nombre real posterior no se pisa
# ---------------------------------------------------------------------------
def _estado(**kw):
    base = dict(thread_id="wa-56900000000", intake_respuestas={},
                contacto={}, messages=[], lead_nombre=None, lead_email=None)
    base.update(kw)
    return base


def test_hidratacion_no_propaga_legado_contaminado():
    st = _estado(lead_nombre="Deudor De Pension",
                 contacto={"nombre": "Deudor De Pension"})
    out = _hidratar_contacto(st)
    resp = (out or {}).get("intake_respuestas", {})
    assert "nombre" not in resp                       # nunca se hidrata basura
    rech = (out or {}).get("contacto", {}).get("_nombres_rechazados", [])
    assert "Deudor De Pension" in rech                # queda trazado


def test_hidratacion_descarta_memoria_corta_sucia():
    st = _estado(intake_respuestas={"nombre": "Papá De Un Niño De"},
                 lead_email="c@gmail.com")
    out = _hidratar_contacto(st)
    assert "nombre" not in out["intake_respuestas"]
    # lead_email ya estaba en state; _hidratar_contacto no devuelve
    # updates cuando no hay novedad en ese campo. Sigue en state.
    assert st["lead_email"] == "c@gmail.com"


def test_hidratacion_historial_soy_adjetivo_no_contamina():
    st = _estado(messages=[HumanMessage(
        content="Soy papá de un niño de 5 años y no me dejan verlo")])
    out = _hidratar_contacto(st)
    assert out is None or "nombre" not in out.get("intake_respuestas", {})


def test_hidratacion_historial_nombre_real_registra_origen():
    st = _estado(messages=[HumanMessage(content="Mi nombre es Camila Carbullanca")])
    out = _hidratar_contacto(st)
    assert out["intake_respuestas"]["nombre"] == "Camila Carbullanca"
    assert out["lead_nombre"] == "Camila Carbullanca"
    assert out["contacto"]["nombre_origen"] == "historial:mi_nombre_es"


def test_hidratacion_mantiene_nombre_real_frente_a_soy_adjetivo():
    st = _estado(
        lead_nombre="Claudio Martínez",
        messages=[
            HumanMessage(content="Soy Claudio Martínez"),
            HumanMessage(content="Soy independiente, trabajo por honorarios"),
        ],
    )
    out = _hidratar_contacto(st) or {}
    # memoria larga válida gana: no se re-extrae del historial
    assert out.get("intake_respuestas", {}).get("nombre") == "Claudio Martínez"
    assert "lead_nombre" not in out                   # ya existía, no se pisa


def test_precaptura_sin_contaminacion():
    st = {"intake_respuestas": {}, "query": "Soy deudora de pensión"}
    assert _precaptura_contacto(st) is None

    st = {"intake_respuestas": {}, "query": "soy Camila Carbullanca, mi correo es camilacsarai@gmail.com"}
    out = _precaptura_contacto(st)
    assert out["nombre"] == "Camila Carbullanca"
    assert out["email"] == "camilacsarai@gmail.com"
    assert out["_nombre_origen"] == "soy"             # origen registrado
