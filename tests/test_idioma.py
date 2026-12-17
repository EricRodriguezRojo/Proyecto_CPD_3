"""
Pruebas del selector de idioma de la web y del asistente (inglés / español).

Qué comprueban : (1) el formato de los números y los textos sueltos en cada idioma, (2) que una conversación entera en español no deja frases
                 en inglés, (3) que las cifras y las provincias recomendadas son las mismas en los dos idiomas (solo cambia el texto),
                 (4) que el inglés, que es el idioma por defecto, sigue igual, (5) que la web cambia de idioma y rehace la conversación,
                 (6) que TODA la web (chat, simulador, panel de modelos y las 11 secciones de datos) carga en español sin errores, que los dos
                 conmutadores de idioma (cabecera del chat y barra lateral) van sincronizados y que no quedan textos en inglés en el simulador.
Ejecutar       : .venv\\Scripts\\python.exe -m pytest tests/test_idioma.py -q       (~1 minuto por el Monte Carlo)
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modelos"))
import asistente_cpd as ac  # noqa: E402
import simulador as sim  # noqa: E402

# Una conversación que recorre casi todas las respuestas del asistente (misma intención en cada idioma)
CONVERSACION = {
    "en": ["30 MW", "I don't know", "with air cooling", "1.3", "I don't know", "and the water?", "would it pay off?", "and in Soria?", "Alcobendas",
           "explain the ranking", "what did you assume?", "give me the table", "how many jobs?", "regulatory risk?", "what about grid capacity?",
           "which is the worst province for a large one?", "and the best?", "with 50 MW", "with evaporative cooling", "racks and 5 ms latency",
           "help", "thanks", "restart"],
    "es": ["30 MW", "no lo sé", "con refrigeración por aire", "1,3", "no lo sé", "¿y el agua?", "¿saldría rentable?", "¿y en Soria?", "Alcobendas",
           "explica el ranking", "¿qué has supuesto?", "dame la tabla", "¿cuántos empleos crea?", "¿riesgo regulatorio?", "¿y la capacidad de la red?",
           "¿cuál es la peor provincia para uno grande?", "¿y la mejor?", "con 50 MW", "con refrigeración evaporativa", "racks y latencia de 5 ms",
           "ayuda", "gracias", "reiniciar"],
}
# Palabras inglesas que no deben aparecer en una respuesta en español
INGLES = re.compile(r"\b(the|would|your|with|which|about|have|data center|score|water|electricity|assum\w+|years?|province[s]?|cooling|and the)\b", re.I)


def _conversar(idioma: str) -> tuple[ac.Asistente, list[ac.Respuesta]]:
    a = ac.Asistente(idioma=idioma)
    return a, [a.saludo()] + [a.responder(t) for t in CONVERSACION[idioma][:-1]]       # sin el «restart» final (borraría el resultado)


@pytest.fixture(scope="module")
def en():
    return _conversar("en")


@pytest.fixture(scope="module")
def es_():
    return _conversar("es")


# ------------------------------------------------------------------------------------------- formato y textos sueltos
def test_formato_de_numeros_segun_idioma():
    assert (sim.es(1234.5), sim.limpio(1.30, 2), sim.pct("5")) == ("1,234.5", "1.3", "5%")             # fuera de un bloque: inglés
    with sim.en_idioma("es"):
        assert (sim.es(1234.5), sim.limpio(1.30, 2), sim.limpio(30.0), sim.pct("5")) == ("1.234,5", "1,3", "30", "5 %")
        assert sim.eur_llano(3e8) == "300 millones de euros" and sim.eur_llano(1e6) == "1 millón de euros"
        assert sim.eur_llano(2.5e5) == "250 mil euros"
        assert sim.resultado_roi(0.25) == "ganar 25 € por cada 100 € invertidos" and sim.resultado_roi(-0.4, True).startswith("perdiendo 40")
        assert sim.pct_agua(0.004) == "menos del 0,01 %" and sim.pct_agua(0.17) == "el 0,17 %"
    assert sim.eur_llano(3e8) == "300 million euros"                                                     # al salir del bloque vuelve el inglés


def test_el_idioma_se_restaura_aunque_haya_un_error():
    with pytest.raises(RuntimeError):
        with sim.en_idioma("es"):
            raise RuntimeError("fallo")
    assert sim.idioma_actual() == "en"


def test_idioma_desconocido_da_error():
    with pytest.raises(ValueError):
        ac.Asistente(idioma="fr")
    with pytest.raises(ValueError):
        with sim.en_idioma("fr"):
            pass


def test_el_ingles_es_el_idioma_por_defecto():
    assert ac.Asistente().idioma == "en" and ac.Asistente().saludo().texto.startswith("Hi!")
    assert ac.Asistente(idioma="es").saludo().texto.startswith("¡Hola!")


# ------------------------------------------------------------------------------------------- conversación en español
def test_conversacion_en_espanol_sin_frases_en_ingles(es_):
    _, resp = es_
    for r in resp:
        sospechosas = [m.group(0) for m in INGLES.finditer(r.texto)]
        assert not sospechosas, f"quedan palabras en inglés {sospechosas} en: {r.texto[:160]}"
        if r.tabla is not None:
            assert not INGLES.search(" ".join(map(str, r.tabla.columns))), list(r.tabla.columns)


def test_la_tabla_de_la_recomendacion_sale_en_espanol(es_):
    _, resp = es_
    tabla = next(r.tabla for r in resp if r.tabla is not None)
    assert list(tabla.columns)[:3] == ["Posición", "Provincia", "Nota (0-100)"]
    assert set(tabla["Falta de agua"]) <= {"Bajo", "Medio", "Alto"}


def test_el_espanol_usa_formato_espanol_de_numeros(es_):
    _, resp = es_
    texto = " ".join(r.texto for r in resp)
    assert re.search(r"\d\.\d{3}\b", texto) and re.search(r"\d,\d", texto)                 # 115.200 litros, 5,0 %
    assert " %" in texto and not re.search(r"\d%", texto), "en español el signo % va con un espacio"


# ------------------------------------------------------------------------------------------- mismas cifras en los dos idiomas
def test_mismas_provincias_y_mismos_datos_en_los_dos_idiomas(en, es_):
    (a_en, r_en), (a_es, r_es) = en, es_
    assert a_en.datos == a_es.datos
    assert list(a_en.resultado["ranking"]["provincia"]) == list(a_es.resultado["ranking"]["provincia"])
    for fila in ("nota_topsis", "cuota_pct"):
        assert list(a_en.resultado["ranking"][fila]) == list(a_es.resultado["ranking"][fila])
    # la primera recomendación nombra las mismas tres provincias
    top = list(a_en.resultado["ranking"]["provincia"].head(3))
    rec_en = next(r for r in r_en if "Recommended provinces" in r.texto)
    rec_es = next(r for r in r_es if "Provincias recomendadas" in r.texto)
    assert all(p in rec_en.texto and p in rec_es.texto for p in top)
    assert len(rec_en.tabla) == len(rec_es.tabla) == 3
    assert list(rec_en.tabla.iloc[:, 2]) == list(rec_es.tabla.iloc[:, 2])                   # las notas (columna 3) coinciden


def test_las_respuestas_del_motor_tienen_las_mismas_cifras_en_los_dos_idiomas():
    parcial = {"potencia_ti_mw": 30, "refrigeracion": "aire", "pue": 1.3}
    r_en = sim.simular(parcial, top_n=3, evaluar_top=False)
    with sim.en_idioma("es"):
        r_es = sim.simular(parcial, top_n=3, evaluar_top=False)
    cifras = lambda t: re.findall(r"\d[\d.,]*\d|\d", re.sub(r"[.,]", "", t))                # noqa: E731  (solo los dígitos, sin separadores)
    assert len(r_en["respuestas"]) == len(r_es["respuestas"]) == 8
    for x, y in zip(r_en["respuestas"], r_es["respuestas"]):
        assert x["nivel"] == y["nivel"]
        assert cifras(x["respuesta"]) == cifras(y["respuesta"]), (x["pregunta"], x["respuesta"], y["respuesta"])


def test_entiende_los_ejemplos_en_espanol_de_la_pantalla():
    import importlib.util
    spec = importlib.util.spec_from_file_location("chat_cpd", Path(__file__).resolve().parents[1] / "app" / "chat_cpd.py")
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)
    d = ac.extraer(chat.EJEMPLOS_ES[0])
    assert (d["potencia_ti_mw"], d["refrigeracion"], d["pue"], d["inversion_eur"]) == (30.0, "aire", 1.3, 300e6)
    assert ac.extraer(chat.EJEMPLOS_ES[1]) == {"potencia_ti_mw": 20.0, "refrigeracion": "evaporativa"}
    assert ac.extraer(chat.EJEMPLOS_ES[2])["refrigeracion"] == "inmersion" and ac.extraer(chat.EJEMPLOS_ES[2])["potencia_ti_mw"] == 5.0
    d4 = ac.extraer(chat.EJEMPLOS_ES[3])
    assert (d4["potencia_ti_mw"], d4["refrigeracion"], d4["trafico_pico_gbps"], d4["renovable_pct"]) == (80.0, "aire", 120.0, 60.0)


@pytest.mark.parametrize("frase", ["no lo sé", "no lo se", "ni idea", "no tengo idea"])
def test_no_lo_se_en_espanol(frase):
    a = ac.Asistente(idioma="es")
    a.responder("30 MW con refrigeración por aire")
    assert a.esperando == "pue"
    r = a.responder(frase)
    assert "pue" in a.saltadas and "invertir" in r.texto and a.esperando == "inversion_eur"


# ------------------------------------------------------------------------------------------- la web
def test_la_web_cambia_de_idioma_y_rehace_la_conversacion():
    from streamlit.testing.v1 import AppTest
    app = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=180).run()
    chat = lambda: " ".join(m.markdown[0].value for m in at.chat_message if m.markdown)            # noqa: E731
    selector = next(r for r in at.radio if r.key == "idioma_chat")
    assert selector.value == "en" and "Hi!" in chat()
    at.chat_input[0].set_value("a 30 MW data center with air cooling, PUE 1.3 and 300 million").run()
    assert "Recommended provinces" in chat()
    next(r for r in at.radio if r.key == "idioma_chat").set_value("es").run()
    assert not at.exception and "Provincias recomendadas" in chat() and "Recommended provinces" not in chat()
    assert [h.value for h in at.header] == ["💬 ¿Dónde debería instalar mi centro de datos?"]
    at.chat_input[0].set_value("¿y el agua?").run()
    assert not at.exception and "en las tres provincias recomendadas" in chat()
    next(b for b in at.button if "Empezar de nuevo" in b.label).click().run()
    assert "¡Hola!" in chat(), "al empezar de nuevo se mantiene el idioma elegido"


# ------------------------------------------------------------------------------------------- toda la web en español
APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
RESTOS_EN = re.compile(r"\b(the|your|with|which|Province|Calculate|Cooling|Download|Ranking validation|Trends|Charts|Year|Population)\b")


@pytest.fixture()
def web_es(monkeypatch):
    """La web arrancada en español (con la variable CPD_IDIOMA, igual que haría un usuario)."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CPD_IDIOMA", "es")
    return AppTest.from_file(APP, default_timeout=240).run()


def test_toda_la_web_carga_en_espanol(web_es):
    assert not web_es.exception
    menu = list(web_es.sidebar.radio[0].options)
    assert menu == ["💬 Asistente", "🧪 Simulador de centros de datos", "📊 Panel de modelos", "🗄️ Datos y análisis (equipo)"]
    for opcion in menu:
        web_es.sidebar.radio[0].set_value(opcion).run()
        assert not web_es.exception, f"{opcion}: {[e.value for e in web_es.exception]}"
    secciones = list(web_es.sidebar.selectbox[0].options)
    assert len(secciones) == 11 and secciones[0] == "🏠 Inicio"
    for seccion in secciones:
        web_es.sidebar.selectbox[0].set_value(seccion).run()
        assert not web_es.exception, f"{seccion}: {[e.value for e in web_es.exception]}"


def test_el_simulador_en_espanol_no_deja_textos_en_ingles(web_es):
    web_es.sidebar.radio[0].set_value("🧪 Simulador de centros de datos").run()
    assert not web_es.exception
    etiquetas = [w.label for w in (*web_es.number_input, *web_es.selectbox, *web_es.slider)]
    assert {"Potencia TI (MW)", "Refrigeración", "PUE objetivo"} <= set(etiquetas)
    textos = [web_es.header[0].value, *[i.value for i in web_es.info], *[c.value for c in web_es.caption], *[m.label for m in web_es.metric]]
    textos += [tab.label for tab in web_es.tabs]
    for texto in textos:
        assert not RESTOS_EN.search(texto), f"queda inglés: {texto[:120]}"
    ranking = [d.value for d in web_es.dataframe if {"Posición", "Provincia", "Nota TOPSIS"} <= set(d.value.columns)]
    assert ranking and set(ranking[0]["Riesgo hídrico"]) <= {"Bajo", "Medio", "Alto", "sin dato"}


def test_el_panel_de_modelos_en_espanol(web_es):
    web_es.sidebar.radio[0].set_value("📊 Panel de modelos").run()
    assert not web_es.exception
    assert web_es.header[0].value == "📊 Panel de modelos (Fase 5)"
    assert [tab.label for tab in web_es.tabs] == ["⚡ Demanda a 10 años", "📈 Tendencias", "✅ Validación del ranking", "🤖 Contraste con modelos"]


def test_los_hallazgos_clave_salen_en_espanol(web_es):
    web_es.sidebar.radio[0].set_value("🗄️ Datos y análisis (equipo)").run()
    web_es.sidebar.selectbox[0].set_value("🔬 Análisis (Fase 4)").run()
    assert not web_es.exception
    texto = " ".join(m.value for m in web_es.markdown)
    assert "Las provincias más pobladas tienen más centros de datos" in texto and "The more populated" not in texto


def test_los_dos_conmutadores_estan_sincronizados():
    """Cambiar el idioma en la cabecera del chat actualiza también el de la barra lateral y viceversa."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=240).run()
    conmutador = lambda clave: next(r for r in at.radio if r.key == clave)      # noqa: E731
    assert conmutador("idioma_chat").value == conmutador("idioma_barra").value == "en"
    conmutador("idioma_barra").set_value("es").run()
    assert conmutador("idioma_chat").value == "es" and conmutador("idioma_barra").value == "es"
    assert at.sidebar.radio[0].options[1] == "🧪 Simulador de centros de datos"
    conmutador("idioma_chat").set_value("en").run()
    assert conmutador("idioma_barra").value == "en" and at.sidebar.radio[0].options[1] == "🧪 Data center simulator"
    assert not at.exception


def test_el_idioma_elegido_se_mantiene_al_cambiar_de_pantalla():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=240).run()
    next(r for r in at.radio if r.key == "idioma_barra").set_value("es").run()
    at.sidebar.radio[0].set_value("🧪 Simulador de centros de datos").run()
    assert at.header[0].value == "🧪 Simulador de centros de datos" and not at.exception
    next(r for r in at.radio if r.key == "idioma_barra").set_value("en").run()
    at.sidebar.radio[0].set_value("🧪 Data center simulator").run()      # (AppTest reenvía el menú por texto: se vuelve a elegir)
    assert at.header[0].value == "🧪 Data center simulator" and not at.exception
    assert {"IT power (MW)", "Cooling", "Target PUE"} <= {w.label for w in (*at.number_input, *at.selectbox, *at.slider)}
