"""
Pruebas de humo de la web (Streamlit) sin navegador: ejecuta `app/streamlit_app.py` con `streamlit.testing.v1.AppTest`.

Qué comprueban : (1) la web arranca directamente en el chat, (2) una conversación completa por la web da la recomendación esperada,
                 (3) las 4 vistas principales y las 11 secciones de datos cargan sin excepciones, (4) el simulador, con unos datos
                 concretos, devuelve el mismo ranking que el cálculo independiente.
Ejecutar       : .venv\\Scripts\\python.exe -m pytest tests/test_web_humo.py -q
"""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verificacion_independiente as vi  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
FRASE = "I want a 30 MW data center with air cooling, PUE 1.3 and 300 million"


@pytest.fixture(scope="module")
def web() -> AppTest:
    """La web arrancada una sola vez para todo el módulo."""
    return AppTest.from_file(APP, default_timeout=180).run()


def _texto_chat(at: AppTest) -> str:
    return " ".join(m.markdown[0].value for m in at.chat_message if m.markdown)


def test_la_web_arranca_en_el_chat_sin_errores(web):
    assert not web.exception
    assert len(web.chat_input) == 1, "debe haber una caja de chat"
    assert "power" in _texto_chat(web), "el asistente saluda y pregunta la potencia"
    assert web.sidebar.radio[0].options[0].endswith("Assistant"), "el chat es la primera opción"


def test_conversacion_completa_por_la_web():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.chat_input[0].set_value(FRASE).run()
    assert not at.exception
    esperado = [p for p, _ in vi.ranking_independiente(30, 1.3, "aire")[:3]]
    texto = _texto_chat(at)
    assert all(p in texto for p in esperado), f"el chat debería recomendar {esperado}"
    at.chat_input[0].set_value("which is the worst province for a large one?").run()
    assert not at.exception and vi.ranking_independiente(80, 1.4, "aire")[-1][0] in _texto_chat(at)


def test_vistas_principales_cargan(web):
    for opcion in web.sidebar.radio[0].options:
        web.sidebar.radio[0].set_value(opcion).run()
        assert not web.exception, f"{opcion}: {[e.value for e in web.exception]}"


def test_las_11_secciones_de_datos_cargan(web):
    web.sidebar.radio[0].set_value("🗄️ Data and analysis (team)").run()
    secciones = web.sidebar.selectbox[0].options
    assert len(secciones) == 11
    for s in secciones:
        web.sidebar.selectbox[0].set_value(s).run()
        assert not web.exception, f"{s}: {[e.value for e in web.exception]}"


def test_el_simulador_da_el_ranking_independiente():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.radio[0].set_value("🧪 Data center simulator").run()
    nuevo = lambda lista, etiqueta: next(w for w in lista if w.label == etiqueta)  # noqa: E731
    nuevo(at.number_input, "IT power (MW)").set_value(30.0)
    nuevo(at.selectbox, "Cooling").set_value("aire")
    nuevo(at.slider, "Target PUE").set_value(1.3)
    at.button[0].click().run()
    assert not at.exception
    tablas = [d.value for d in at.dataframe if {"Position", "Province"} <= set(d.value.columns)]    # la tabla del ranking
    assert tablas, "el simulador debe mostrar el ranking en una tabla"
    esperado = [p for p, _ in vi.ranking_independiente(30, 1.3, "aire")[:3]]
    assert list(tablas[0]["Province"].head(3)) == esperado
