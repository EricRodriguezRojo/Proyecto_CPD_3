"""
Pruebas automáticas del simulador y del asistente (Fase 5 · Paso 6).

Qué comprueban : (1) la lectura de frases libres (en inglés y en español: el asistente contesta en inglés pero entiende las dos lenguas),
                 (2) los valores por defecto y los errores de entrada, (3) que el simulador devuelve las 8 respuestas y que el ranking
                 reacciona al tipo de CPD, (4) varias conversaciones del asistente (datos sueltos, todo en una frase, «no sé»,
                 cambio de un dato, provincias y municipios, nombres ambiguos).
Ejecutar       : .venv\\Scripts\\python.exe -m pytest tests -q       (tarda ~1 minuto por el Monte Carlo)
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modelos"))
import asistente_cpd as ac  # noqa: E402
import simulador as sim  # noqa: E402


# ------------------------------------------------------------------------------------ lectura de frases
@pytest.mark.parametrize("frase, esperado", [
    # --- inglés (idioma principal del asistente)
    ("a 30 MW data center", {"potencia_ti_mw": 30.0}),
    ("thirty megawatts", {"potencia_ti_mw": 30.0}),
    ("5,000 kW of power", {"potencia_ti_mw": 5.0}),
    ("PUE of 1.3", {"pue": 1.3}),
    ("with air cooling", {"refrigeracion": "aire"}),
    ("evaporative cooling towers", {"refrigeracion": "evaporativa"}),
    ("liquid immersion", {"refrigeracion": "inmersion"}),
    ("an investment of 250 million", {"inversion_eur": 250e6}),
    ("1.5 billion euros", {"inversion_eur": 1.5e9}),
    ("120 Gbps of traffic", {"trafico_pico_gbps": 120.0}),
    ("60% renewable energy", {"renovable_pct": 60.0}),
    ("with a high electricity price", {"escenario_precio": "alto"}),
    # --- español (la entrada sigue entendiéndose)
    ("un CPD de 30 MW", {"potencia_ti_mw": 30.0}),
    ("5000 kW de potencia", {"potencia_ti_mw": 5.0}),
    ("PUE 1,3", {"pue": 1.3}),
    ("con refrigeración por aire", {"refrigeracion": "aire"}),
    ("torres de refrigeración evaporativa", {"refrigeracion": "evaporativa"}),
    ("inmersión líquida", {"refrigeracion": "inmersion"}),
    ("una inversión de 250 millones", {"inversion_eur": 250e6}),
    ("1,5 mil millones", {"inversion_eur": 1.5e9}),
    ("120 Gbps de tráfico", {"trafico_pico_gbps": 120.0}),
    ("60 % renovable", {"renovable_pct": 60.0}),
])
def test_extraer_datos(frase, esperado):
    assert {k: v for k, v in ac.extraer(frase).items() if k in esperado} == esperado


def test_respuesta_desnuda_a_la_pregunta_pendiente():
    assert ac.extraer("20", "potencia_ti_mw") == {"potencia_ti_mw": 20.0}
    assert ac.extraer("200", "inversion_eur") == {"inversion_eur": 200e6}
    assert ac.extraer("hola") == {} and ac.extraer("hello") == {}


@pytest.mark.parametrize("texto, valor", [("1.3", 1.3), ("1,3", 1.3), ("1,500", 1500.0), ("1.500", 1500.0),
                                           ("2,500.75", 2500.75), ("2.500,75", 2500.75)])
def test_numeros_en_formato_ingles_y_espanol(texto, valor):
    """Un separador seguido de exactamente 3 cifras es de miles; si no, es la coma decimal; si hay los dos, manda el último."""
    assert ac.a_numero(texto) == valor


# --------------------------------------------------------------------------------------- entradas
def test_completar_aplica_supuestos_declarados():
    e, supuestos = sim.completar({"potencia_ti_mw": 10, "refrigeracion": "aire"})
    assert e["pue"] == 1.4 and e["inversion_eur"] == 100e6 and e["personal"] == 30
    assert len(supuestos) == 4                                   # PUE, inversión, personal y vida útil


@pytest.mark.parametrize("entrada", [
    {"refrigeracion": "aire"},                                    # falta la potencia
    {"potencia_ti_mw": 10},                                       # falta la refrigeración
    {"potencia_ti_mw": 5000, "refrigeracion": "aire"},            # potencia fuera de rango
    {"potencia_ti_mw": 10, "refrigeracion": "magia"},             # refrigeración desconocida
    {"potencia_ti_mw": 10, "refrigeracion": "aire", "pue": 0.8},  # PUE imposible
])
def test_completar_rechaza_entradas_invalidas(entrada):
    with pytest.raises(ValueError):
        sim.completar(entrada)


# ---------------------------------------------------------------------------------------- simulador
@pytest.fixture(scope="module")
def resultado_agua():
    return sim.simular({"potencia_ti_mw": 20, "refrigeracion": "evaporativa"}, top_n=2)


def test_simular_devuelve_las_8_preguntas_y_un_ranking_coherente(resultado_agua):
    r = resultado_agua
    assert len(r["respuestas"]) == 8
    assert len(r["ranking"]) == 45 and r["ranking"]["posicion"].min() == 1
    assert abs(sum(r["pesos"].values()) - 100) < 1e-6
    assert r["ranking"]["nota_topsis"].between(0, 100).all()
    assert len(r["recomendadas"]) == 2 and r["elegida"] == r["ranking"].iloc[0]["provincia"]


def test_el_tipo_de_refrigeracion_cambia_agua_y_pesos(resultado_agua):
    aire = sim.simular({"potencia_ti_mw": 20, "refrigeracion": "aire"}, evaluar_top=False)
    assert aire["evaluacion"]["agua"]["litros_dia"] < resultado_agua["evaluacion"]["agua"]["litros_dia"] / 5
    assert aire["pesos"]["agua"] < resultado_agua["pesos"]["agua"]          # el ranking da menos peso al agua


def test_un_cpd_enorme_en_una_provincia_pequena_es_alto_impacto():
    r = sim.simular({"potencia_ti_mw": 80, "refrigeracion": "aire"}, provincia="Soria", evaluar_top=False)
    assert r["evaluacion"]["energia"]["veredicto"] == "Alto impacto"


def test_provincia_sin_datos_se_evalua_sin_romper():
    r = sim.simular({"potencia_ti_mw": 10, "refrigeracion": "aire"}, provincia="Girona", evaluar_top=False)
    niveles = {x["pregunta"]: x["nivel"] for x in r["respuestas"]}
    assert niveles["Is there enough energy available?"] == "sin dato"


# ------------------------------------------------------------------------------------------ lugares
def test_buscar_municipio_ok_ambiguo_y_erratas():
    assert sim.buscar_municipio("Alcobendas")["provincia"] == "Madrid"
    assert sim.buscar_municipio("Villanueva")["estado"] in ("ambiguo", "no_encontrado")
    assert sim.buscar_municipio("Alcobendsa")["estado"] == "aproximado"      # se sugiere, no se usa sin confirmar
    assert sim.buscar_municipio("Zzzzzz")["estado"] == "no_encontrado"


def test_nombres_provincia_con_alias():
    assert sim.nombres_provincia("¿y en La Coruña?") == ["A Coruña"]
    assert sim.nombres_provincia("en Vizcaya") == ["Bizkaia"]
    assert sim.nombres_provincia("30 MW") == []


# ------------------------------------------------------------------------------------- conversaciones
JERGA = [r"Monte Carlo", r"threshold", r"umbral", r"TOPSIS", r"OPEX", r"\bNPV\b", r"\bIRR\b", r"\bVAN\b", r"\bTIR\b", r"\bROI\b", r"WUE",
         r"Prophet", r"payback", r"M€", r"\bP10\b", r"\bP90\b"]


def test_las_respuestas_no_usan_jerga():
    """El chat debe hablar en lenguaje corriente: ninguna sigla ni término técnico sin traducir (el PUE sí se explica al preguntarlo)."""
    a = ac.Asistente()
    textos = [a.responder("I want a 30 MW data center with air cooling, PUE 1.3 and 300 million").texto]
    for frase in ["would it pay off?", "and the water?", "the worst province for a large one", "and in Soria?", "explain the ranking", "what did you assume?",
                  "what happens in 10 years?", "and the environmental risk?", "how much does it cost?", "and in Girona?",
                  "¿saldría rentable?", "¿y el agua?"]:                       # además, preguntas en español: la respuesta sigue siendo en inglés sin jerga
        textos.append(a.responder(frase).texto)
    for texto in textos:
        for patron in JERGA:
            assert not re.search(patron, texto), f"jerga «{patron}» en: {texto[:200]}"


FRASE_30MW = "I want a 30 MW data center with air cooling, PUE 1.3 and 300 million"
FRASE_30MW_ES = "Quiero un CPD de 30 MW con refrigeración por aire, PUE 1,3 y 300 millones"   # la misma, en español


def test_recomendacion_un_bloque_distinto_por_provincia():
    """El top 3 se cuenta provincia a provincia con SUS datos (no solo el detalle de la primera)."""
    r = ac.Asistente().responder(FRASE_30MW)
    provs = list(r.tabla["Province"])
    assert len(provs) == 3
    for p in provs:
        assert re.search(rf"####[^\n]*{re.escape(p)}", r.texto), f"falta el bloque de {p}"
    for apartado in ("Electricity", "Water"):                   # dependen de la provincia (su consumo y sus embalses)
        lineas = [l for l in r.texto.splitlines() if f"**{apartado}.**" in l]
        assert len(lineas) == 3 and len(set(lineas)) == 3, f"{apartado} debe tener cifras propias en cada provincia"
    # el dinero casi no varía entre provincias (mismo precio de la luz e ingresos en toda España; solo cambia el PUE por el clima)
    assert len([l for l in r.texto.splitlines() if "**Money.**" in l]) == 3


def test_seguimiento_por_provincia():
    a = ac.Asistente()
    provs = list(a.responder(FRASE_30MW).tabla["Province"])
    todas = a.responder("and the water?").texto                    # sin provincia concreta: una respuesta por cada una de las 3
    assert all(p in todas for p in provs)
    a.responder(provs[1])                                        # el usuario elige una provincia
    una = a.responder("and the water?").texto
    assert provs[1] in una and provs[0] not in una


def test_provincia_pedida_aparte_tiene_su_bloque():
    a = ac.Asistente()
    a.responder(FRASE_30MW)
    a.responder("and in Soria?")
    r = a.responder("with evaporative cooling")
    assert re.search(r"####\s*📍[^\n]*Soria", r.texto)          # además del top 3, la que preguntó
    assert len(r.tabla) == 3


def _peor_y_mejor(mw, ref="aire", pue=None):
    """La peor y la mejor provincia según el propio ranking (para comparar con lo que dice el chat)."""
    r = sim.ranking_cpd(sim.completar({"potencia_ti_mw": mw, "refrigeracion": ref, **({"pue": pue} if pue else {})})[0])
    return r.sort_values("nota_topsis").iloc[0]["provincia"], r.sort_values("nota_topsis").iloc[-1]["provincia"]


def test_peor_provincia_sin_datos_da_los_tres_tamanos_y_no_toca_la_conversacion():
    a = ac.Asistente()
    a.saludo()                                                   # como hace la app: deja pendiente la pregunta de la potencia
    texto = a.responder("what would be the worst province to set up a data center").texto
    assert _peor_y_mejor(20)[0] in texto                         # la peor del ranking de un CPD mediano
    assert "Small" in texto and "Medium" in texto and "Large" in texto
    assert a.datos == {} and a.resultado is None                 # solo es una curiosidad: no cambia la conversación
    assert "Teruel" in a.responder("cual seria la peor provincia para montar un cpd").texto   # la misma pregunta en español
    assert "power" in a.responder("hello").texto                  # y retoma la pregunta pendiente (la potencia)


def test_peor_y_mejor_segun_tamano_y_megavatios():
    a = ac.Asistente()
    assert _peor_y_mejor(80)[0] in a.responder("the worst province for a large data center").texto
    assert _peor_y_mejor(80)[0] in a.responder("la peor provincia para un cpd grande").texto             # en español, igual
    assert _peor_y_mejor(3)[1] in a.responder("which is the best province for a small one?").texto
    assert _peor_y_mejor(3)[1] in a.responder("¿cuál es la mejor provincia para uno pequeño?").texto
    assert _peor_y_mejor(50, "evaporativa")[0] in a.responder("the worst province for a 50 MW one with evaporative cooling").texto
    assert "between" in a.responder("the worst province for a 9000 MW one").texto           # entrada inválida


def test_peor_con_un_cpd_en_marcha_usa_el_suyo_y_el_peor_caso_no_se_confunde():
    a = ac.Asistente()
    a.responder(FRASE_30MW)
    previo = a.resultado
    assert _peor_y_mejor(30, "aire", 1.3)[0] in a.responder("and the worst one?").texto
    assert a.resultado is previo                                  # no recalcula ni cambia nada
    assert "Profitability" in a.responder("in the worst case, would it pay off?").texto    # «worst case» NO es la pregunta de la peor provincia


def test_eficiencia_se_entiende_como_pue():
    assert ac.extraer("with an energy efficiency of 1.25")["pue"] == 1.25
    assert ac.extraer("con una eficiencia energética de 1,25")["pue"] == 1.25
    assert ac.extraer("PUE 1,3")["pue"] == 1.3 and ac.extraer("PUE of 1.3")["pue"] == 1.3

def test_conversacion_paso_a_paso_y_no_se():
    a = ac.Asistente()
    assert "power" in a.saludo().texto
    assert "cool" in a.responder("30 MW").texto
    assert "I need this to calculate" in a.responder("I don't know").texto    # la refrigeración no se puede suponer
    assert "PUE" in a.responder("air").texto                                   # pregunta por la eficiencia (PUE)
    assert "invest" in a.responder("I don't know").texto                       # el PUE sí admite «no sé»
    r = a.responder("I don't know")
    assert "Recommended provinces" in r.texto and r.tabla is not None and len(r.tabla) == 3
    assert "efficiency (PUE) of 1.4" in r.texto                                # usó el valor típico y lo dijo


def test_conversacion_en_espanol_contesta_en_ingles():
    """La entrada sigue admitiendo español («no sé», «aire»...), pero lo que ve el usuario va en inglés."""
    a = ac.Asistente()
    a.saludo()
    assert "cool" in a.responder("30 MW").texto
    assert "I need this to calculate" in a.responder("no sé").texto
    assert "PUE" in a.responder("aire").texto
    a.responder("no sé")
    r = a.responder("no sé")
    assert "Recommended provinces" in r.texto and len(r.tabla) == 3


def test_conversacion_con_todo_en_una_frase_y_seguimientos():
    a = ac.Asistente()
    r = a.responder(FRASE_30MW)
    assert "Recommended provinces" in r.texto and "300 million euros" in r.texto
    assert "water shortage" in a.responder("and the water?").texto
    soria = a.responder("and in Soria?").texto
    assert "Soria" in soria and "very big impact" in soria
    cambio = a.responder("with evaporative cooling")
    assert "I recalculated it" in cambio.texto and "evaporative" in cambio.texto
    assert "Madrid" in a.responder("municipality Alcobendas").texto
    assert "How the ranking is calculated" in a.responder("explain the ranking").texto


def test_todo_en_una_frase_en_espanol_da_lo_mismo_que_en_ingles():
    """La frase en español y su traducción al inglés deben producir exactamente los mismos datos y el mismo top 3."""
    en, es = ac.Asistente(), ac.Asistente()
    r_en, r_es = en.responder(FRASE_30MW), es.responder(FRASE_30MW_ES)
    assert en.datos == es.datos
    assert list(r_en.tabla["Province"]) == list(r_es.tabla["Province"])


def test_datos_invalidos_se_rechazan_con_mensaje():
    a = ac.Asistente()
    assert "between" in a.responder("a 9000 MW data center").texto
    assert "between" in a.responder("un CPD de 9000 MW").texto
    assert a.datos == {}


def test_reiniciar_y_ayuda():
    a = ac.Asistente()
    a.responder("a 10 MW data center with air cooling")
    assert a.datos
    assert "power" in a.responder("start again").texto and a.datos == {}
    assert "I recommend" in a.responder("help").texto
    a.responder("CPD de 10 MW con aire")
    assert "power" in a.responder("reiniciar").texto and a.datos == {}         # los comandos en español también valen
    assert "I recommend" in a.responder("ayuda").texto
