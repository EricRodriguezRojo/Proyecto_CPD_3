"""
Páginas Streamlit del simulador de CPD y de los dashboards de modelos (Fase 5 · Paso 6c).

Qué hace : - `simulador()`: formulario con las características del CPD y 4 pestañas (ranking de provincias, detalle de una provincia
             con las 8 preguntas del enunciado, comparación de escenarios, supuestos y límites).
           - `dashboard_modelos()`: previsión de demanda a 10 años, tendencias, validación del ranking y control con modelos.
           Todo el cálculo está en modelos/simulador.py (esta capa solo pinta); no entrena nada.
           Idioma: los textos están en inglés y en español (`t(inglés, español)` de app/idioma_app.py; el usuario elige en el conmutador
           English / Español). Los códigos internos (aire, base, Viable, Bajo...) no cambian y se traducen solo al mostrarlos; los textos de
           los ficheros de análisis vienen en español y solo se traducen al inglés.
Entrada  : data/analysis/parquet/*, data/warehouse/parquet/* y modelos/config_supuestos.toml
Ejecutar : forma parte de la app principal: streamlit run app/streamlit_app.py  (secciones «Simulador» y «Dashboard de modelos»)
"""
import re
import sys
from functools import partial
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modelos"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import formulas_cpd as f  # noqa: E402
import idioma_app as ia  # noqa: E402
import ranking_multicriterio as rk  # noqa: E402
import simulador as sim  # noqa: E402
from idioma_app import t  # noqa: E402

ANALISIS = ROOT / "data" / "analysis" / "parquet"
COLOR_RIESGO = {"Bajo": "#2e9e5b", "Medio": "#e8a838", "Alto": "#d64545"}
EMOJI = {"ok": "🟢", "atencion": "🟡", "alto": "🔴", "info": "🔵", "sin dato": "⚪"}
CRITERIOS_EN = {"energia": "Energy", "clima": "Climate", "conectividad": "Connectivity", "agua": "Water", "suelo": "Land", "talento": "Talent"}
CRITERIOS_ES = {"energia": "Energía", "clima": "Clima", "conectividad": "Conectividad", "agua": "Agua", "suelo": "Suelo", "talento": "Talento"}
ESCENARIOS_EN = {"alto": "high", "base": "base", "bajo": "low"}                # escenarios de demanda tal y como se muestran
ESCENARIOS_ES = {"alto": "alto", "base": "base", "bajo": "bajo"}
ORDINALES = {1: ("1st", "1.ª"), 2: ("2nd", "2.ª"), 3: ("3rd", "3.ª")}

# Textos de los ficheros de análisis (están en español en los parquet): se traducen al inglés solo para mostrarlos
BLOQUES_EN = {"simulador": "simulator", "energia": "energy", "agua": "water", "economico": "economic", "emisiones": "emissions"}
BLOQUES_ES = {"simulador": "simulador", "energia": "energía", "agua": "agua", "economico": "económicas", "emisiones": "emisiones"}
MODELOS_EN = {"Año anterior (línea base)": "Previous year (baseline)", "Prophet (plana)": "Prophet (flat)", "Prophet (lineal)": "Prophet (linear)",
              "Línea base (siempre la proporción)": "Baseline (always the proportion)", "Regresión logística": "Logistic regression",
              "Nota TOPSIS (45 provincias, sin entrenar)": "TOPSIS score (45 provinces, untrained)", "(mismas 45)": "(same 45)"}
TENDENCIAS_EN = {"Días de calor extremo": "Extreme-heat days", "Estaciones 5G": "5G stations", "Índice de envejecimiento": "Aging index",
                 "Líneas de fibra (FTTH)": "Fiber lines (FTTH)", "Estudios superiores (% de 15+)": "Higher education (% of 15+)",
                 "Penetración de fibra": "Fiber penetration", "Población": "Population", "Precio del suelo industrial": "Industrial land price",
                 "Tasa de paro": "Unemployment rate", "Temperatura media anual": "Mean annual temperature"}
FIABILIDAD_EN = {"significativa": "significant", "orientativa (pocos puntos)": "indicative (few points)",
                 "no concluyente (puede ser ruido)": "inconclusive (may be noise)"}
COLOR_FIABILIDAD_ES = {"significativa": "#2e9e5b", "orientativa (pocos puntos)": "#e8a838", "no concluyente (puede ser ruido)": "#bbbbbb"}
COLUMNAS_RANKING = {"posicion": ("Position", "Posición"), "provincia": ("Province", "Provincia"), "nota_topsis": ("TOPSIS score", "Nota TOPSIS"),
                    "nota_suma_ponderada": ("Weighted-sum score", "Nota suma ponderada"), "riesgo_energia": ("Electricity risk", "Riesgo eléctrico"),
                    "riesgo_agua": ("Water risk", "Riesgo hídrico"), "puntos_fuertes": ("Strengths", "Puntos fuertes"),
                    "puntos_debiles": ("Weaknesses", "Puntos débiles"), "n_cpds_existentes": ("Existing data centers", "CPDs existentes")}
# Las tablas de comparación del motor traen etiquetas en español; en inglés se traducen aquí
COLUMNAS_COMPARACION_EN = {"Provincia": "Province", "Posición": "Position", "Consumo (GWh/año)": "Consumption (GWh/year)",
                           "Cuota demanda (%)": "Share of demand (%)", "Veredicto energía": "Energy verdict", "Agua (L/día)": "Water (L/day)",
                           "Riesgo hídrico": "Water risk", "OPEX (M€/año)": "OPEX (M€/year)", "ROI mediano (%)": "Median ROI (%)",
                           "P(VAN>0) (%)": "P(NPV>0) (%)", "Emisiones netas (t CO₂)": "Net emissions (t CO₂)", "Escenario": "Scenario"}


# ----------------------------------------------------------------------------------------------- utilidades
def explica(texto: str) -> None:
    """Caja azul con la explicación en lenguaje llano de lo que se está viendo (mismo estilo que el resto de la app)."""
    st.info(t("📖 **What you're looking at:** ", "📖 **Qué estás viendo:** ") + texto)


def crit(k: str) -> str:
    """Nombre del criterio del ranking tal y como se muestra: 'energia' -> 'Energy' / 'Energía'."""
    return (CRITERIOS_ES if ia.idioma() == "es" else CRITERIOS_EN)[k]


def esc(k: str) -> str:
    """Escenario de demanda ('alto'/'base'/'bajo') tal y como se muestra."""
    return (ESCENARIOS_ES if ia.idioma() == "es" else ESCENARIOS_EN)[k]


def riesgo_txt(x: str) -> str:
    """Riesgo interno (Bajo/Medio/Alto/sin dato) -> texto para mostrar."""
    if x == "sin dato":
        return t("no data", "sin dato")
    return x if ia.idioma() == "es" else sim.RIESGO_EN.get(x, x)


def veredicto_txt(x: str) -> str:
    """Veredicto de energía interno (Viable/Atención/Alto impacto/sin dato) -> texto para mostrar."""
    if x == "sin dato":
        return t("no data", "sin dato")
    return x if ia.idioma() == "es" else sim.VEREDICTO_EN.get(x, x)


def etiqueta_refrigeracion(k: str, idioma: str | None = None) -> str:
    """Tipo de refrigeración tal y como se muestra. Los `format_func` reciben el idioma ya fijado (partial) para no depender del estado de la sesión."""
    return sim.ETIQUETA_REFRIGERACION_ES[k] if (idioma or ia.idioma()) == "es" else sim.ETIQUETA_REFRIGERACION[k]


def etiqueta_precio(k: str, idioma: str | None = None) -> str:
    return sim.ETIQUETA_PRECIO_ES[k] if (idioma or ia.idioma()) == "es" else sim.ETIQUETA_PRECIO[k]


def fmt_refri() -> partial:
    return partial(etiqueta_refrigeracion, idioma=ia.idioma())


def fmt_precio() -> partial:
    return partial(etiqueta_precio, idioma=ia.idioma())


def criterios_txt(texto: str) -> str:
    """'conectividad, energia' -> 'Connectivity, Energy' / 'Conectividad, Energía' (criterios del ranking tal y como se muestran)."""
    return re.sub(r"\b(" + "|".join(CRITERIOS_EN) + r")\b", lambda m: crit(m.group(1)), str(texto))


def traducir(texto: str, diccionario: dict) -> str:
    """Sustituye en un texto las expresiones del diccionario. Solo en inglés: los ficheros de análisis ya vienen en español."""
    if ia.idioma() == "es":
        return str(texto)
    for es_, en_ in diccionario.items():
        texto = str(texto).replace(es_, en_)
    return texto


def medida_txt(m: str) -> str:
    """'Solo criterio: energia' -> 'Criterion only: Energy' / 'Solo criterio: Energía'; 'Nota final TOPSIS' -> 'Final TOPSIS score'."""
    m = traducir(m, {"Nota final TOPSIS": "Final TOPSIS score", "Nota suma ponderada": "Weighted-sum score",
                     "Spearman TOPSIS vs suma ponderada": "Spearman TOPSIS vs weighted sum", "Solo criterio: ": "Criterion only: "})
    return criterios_txt(m)


def ranking_visible(r: pd.DataFrame) -> pd.DataFrame:
    """Copia del ranking del motor con columnas y valores en el idioma elegido, para mostrarla o descargarla (el DataFrame del motor no se toca)."""
    v = r[list(COLUMNAS_RANKING)].round(1).copy()
    v["riesgo_energia"] = v["riesgo_energia"].map(veredicto_txt)
    v["riesgo_agua"] = v["riesgo_agua"].map(riesgo_txt)
    v["puntos_fuertes"] = v["puntos_fuertes"].map(criterios_txt)
    v["puntos_debiles"] = v["puntos_debiles"].map(criterios_txt)
    i = 1 if ia.idioma() == "es" else 0
    return v.rename(columns={k: nombres[i] for k, nombres in COLUMNAS_RANKING.items()})


def comparacion_visible(tabla: pd.DataFrame) -> pd.DataFrame:
    """Tabla de comparación del motor lista para mostrar: veredicto y riesgo traducidos y etiquetas de columna en el idioma elegido."""
    tabla = tabla.copy()
    for columna, traduce in (("Veredicto energía", veredicto_txt), ("Riesgo hídrico", riesgo_txt)):
        if columna in tabla.columns:
            tabla[columna] = tabla[columna].map(traduce)
    if ia.idioma() == "en":
        tabla = tabla.rename(columns=COLUMNAS_COMPARACION_EN)
    return tabla.round(1)


@st.cache_data(show_spinner=False)
def leer_analisis(nombre: str) -> pd.DataFrame:
    return pd.read_parquet(ANALISIS / f"{nombre}.parquet")


@st.cache_data(show_spinner=False)
def simular_cacheado(parcial: dict, provincia: str | None, pesos: dict | None, con_top: bool = True, idioma: str = "en") -> dict:
    """`sim.simular` con caché: mismas entradas = mismo resultado sin repetir el Monte Carlo. `con_top` = False omite evaluar las recomendadas.
    `idioma` forma parte de la clave de la caché porque las respuestas del motor salen redactadas en ese idioma."""
    with sim.en_idioma(idioma):
        return sim.simular(parcial, provincia=provincia, pesos=pesos, evaluar_top=con_top)


@st.cache_data(show_spinner=False)
def ranking_cacheado(entrada: dict, pesos: dict | None) -> pd.DataFrame:
    return sim.ranking_cpd(entrada, pesos)


@st.cache_data(show_spinner=False)
def comparar_cacheado(escenarios: dict, provincia: str) -> pd.DataFrame:
    return sim.comparar_escenarios(escenarios, provincia)


def semaforos(items: list[dict]) -> None:
    """Pinta las respuestas de `sim.respuestas` como tarjetas con semáforo."""
    for x in items:
        with st.container(border=True):
            st.markdown(f"{EMOJI[x['nivel']]} **{x['pregunta']}**")
            st.write(x["respuesta"])


# ----------------------------------------------------------------------------------------------- formulario
def formulario() -> dict:
    """Formulario en la barra lateral. Devuelve la entrada PARCIAL (None = «usa el supuesto»); se guarda al pulsar Calcular."""
    cfg = f.cargar_config()["simulador"]
    ej = f.ENTRADA_EJEMPLO
    if "cpd_entrada" not in st.session_state:
        st.session_state["cpd_entrada"] = {"potencia_ti_mw": ej["potencia_ti_mw"], "refrigeracion": ej["refrigeracion"], "pue": ej["pue"],
                                           "inversion_eur": None, "escenario_precio": "base"}
    actual = st.session_state["cpd_entrada"]
    with st.sidebar.form("form_cpd"):
        st.subheader(t("Data center characteristics", "Características del centro de datos"))
        potencia = st.number_input(t("IT power (MW)", "Potencia TI (MW)"), cfg["potencia_minima_mw"], cfg["potencia_maxima_mw"],
                                   float(actual["potencia_ti_mw"]), 1.0,
                                   help=t("Power of the computing equipment. Small 1-5 MW, medium 10-30, hyperscale 50 or more.",
                                          "Potencia de los equipos informáticos. Pequeño 1-5 MW, mediano 10-30, hiperescala 50 o más."))
        refri = st.selectbox(t("Cooling", "Refrigeración"), sim.REFRIGERACIONES, sim.REFRIGERACIONES.index(actual["refrigeracion"]),
                             format_func=fmt_refri(),
                             help=t("It determines the water it uses (WUE) and the weight of the “water” criterion in the ranking.",
                                    "Determina el agua que usa (WUE) y el peso del criterio «agua» en el ranking."))
        pue = st.slider(t("Target PUE", "PUE objetivo"), 1.05, 2.0, float(actual["pue"]), 0.05,
                        help=t("Total energy / servers' energy. 1.4 is typical.", "Energía total / energía de los servidores. Lo habitual es 1,4."))
        auto = st.checkbox(t(f"Estimate the investment (€{es0(cfg['inversion_por_mw_eur'] / 1e6)}M per MW)",
                             f"Estimar la inversión ({es0(cfg['inversion_por_mw_eur'] / 1e6)} M€ por MW)"), value=actual.get("inversion_eur") is None)
        inv = st.number_input(t("Initial investment (M€)", "Inversión inicial (M€)"), 1.0, 20000.0,
                              float((actual.get("inversion_eur") or potencia * cfg["inversion_por_mw_eur"]) / 1e6), 10.0, disabled=auto)
        with st.expander(t("Advanced options", "Opciones avanzadas")):
            personal = st.number_input(t("Staff (0 = estimate)", "Personal (0 = estimar)"), 0, 5000, int(actual.get("personal") or 0))
            vida = st.number_input(t("Useful life (years)", "Vida útil (años)"), 5, 40, int(actual.get("vida_util_anios") or cfg["vida_util_defecto_anios"]))
            trafico = st.number_input(t("Peak traffic (Gbps; 0 = not used)", "Tráfico pico (Gbps; 0 = no se usa)"), 0.0, 100000.0,
                                      float(actual.get("trafico_pico_gbps") or 0.0), 10.0,
                                      help=t("If it exceeds 100 Gbps, the weight of connectivity in the ranking goes up.",
                                             "Si supera los 100 Gbps, sube el peso de la conectividad en el ranking."))
            wue = st.number_input(t("WUE (L/kWh; 0 = typical for the cooling)", "WUE (L/kWh; 0 = el típico de la refrigeración)"), 0.0, 5.0,
                                  float(actual.get("wue") or 0.0), 0.1,
                                  help=t("Liters of water per kWh of servers. If it is 0, the typical value for the cooling type is used.",
                                         "Litros de agua por kWh de servidores. Si es 0, se usa el valor típico del tipo de refrigeración."))
            renov = st.slider(t("% renewable energy", "% de energía renovable"), 0, 100, int(actual.get("renovable_pct") or 0),
                              help=t("It reduces net emissions.", "Reduce las emisiones netas."))
            precio = st.selectbox(t("Energy price scenario", "Escenario de precio de la energía"), sim.ESCENARIOS_PRECIO,
                                  sim.ESCENARIOS_PRECIO.index(actual.get("escenario_precio") or "base"), format_func=fmt_precio())
        if st.form_submit_button(t("Calculate", "Calcular"), type="primary", width="stretch"):
            st.session_state["cpd_entrada"] = {
                "potencia_ti_mw": potencia, "refrigeracion": refri, "pue": pue, "inversion_eur": None if auto else inv * 1e6,
                "personal": personal or None, "vida_util_anios": vida, "trafico_pico_gbps": trafico, "renovable_pct": renov, "wue": wue or None,
                "escenario_precio": precio}
    return dict(st.session_state["cpd_entrada"])


def es0(x: float) -> str:
    return sim.es(x, 0)


# ----------------------------------------------------------------------------------------------- pestañas
def pestana_ranking(res: dict, entrada: dict) -> None:
    r = res["ranking"]
    explica(t("Each province gets a score from 0 to 100 (TOPSIS method) based on six criteria. The weights are adjusted to your data center "
              "(e.g. evaporative cooling → more weight on water). It is a **provincial** ranking: a municipality inherits its province's score.",
              "Cada provincia recibe una nota de 0 a 100 (método TOPSIS) según seis criterios. Los pesos se ajustan a tu centro de datos "
              "(por ejemplo, refrigeración evaporativa → más peso al agua). Es un ranking **provincial**: un municipio hereda la nota de su provincia."))
    cols = st.columns(3)
    for c, i in zip(cols, range(3)):
        c.metric(t(f"{ORDINALES[i + 1][0]} province", f"Provincia {ORDINALES[i + 1][1]}"), r.iloc[i]["provincia"])
        c.caption(t(f"score {sim.es(r.iloc[i]['nota_topsis'])} out of 100", f"nota {sim.es(r.iloc[i]['nota_topsis'])} sobre 100"))
    if res["supuestos"]:
        st.caption(t("Assumptions applied: ", "Supuestos aplicados: ") + "; ".join(res["supuestos"]) + ".")
    top = r.head(15).assign(riesgo_ambiental=lambda d: d["riesgo_ambiental"].map(riesgo_txt),     # en orden de ranking: la 1.ª arriba
                            puntos_fuertes=lambda d: d["puntos_fuertes"].map(criterios_txt),
                            puntos_debiles=lambda d: d["puntos_debiles"].map(criterios_txt))
    fig = px.bar(top, x="nota_topsis", y="provincia", orientation="h", color="riesgo_ambiental",
                 color_discrete_map={riesgo_txt(k): v for k, v in COLOR_RIESGO.items()},
                 category_orders={"riesgo_ambiental": [riesgo_txt(k) for k in ("Bajo", "Medio", "Alto")], "provincia": top["provincia"].tolist()},
                 labels={"nota_topsis": t("TOPSIS score (0-100)", "Nota TOPSIS (0-100)"), "provincia": "",
                         "riesgo_ambiental": t("Environmental risk", "Riesgo ambiental"), "puntos_fuertes": t("Strengths", "Puntos fuertes"),
                         "puntos_debiles": t("Weaknesses", "Puntos débiles"), "cuota_pct": t("Share of demand (%)", "Cuota de la demanda (%)")},
                 hover_data={"puntos_fuertes": True, "puntos_debiles": True, "cuota_pct": ":.2f"})
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0))
    ia.grafico(fig)
    st.caption(t("The color is the approximate environmental risk (the worse of the data center's share of electricity demand and the pressure on the reservoirs).",
                 "El color es el riesgo ambiental aproximado (el peor entre la cuota de demanda eléctrica del centro de datos y la presión sobre los embalses)."))

    with st.expander(t("⚖️ Adjust the weights by hand (sensitivity analysis)", "⚖️ Ajusta los pesos a mano (análisis de sensibilidad)")):
        explica(t("The weights are a team decision. Move them and see how much the ranking changes: if the top stays the same, the conclusion is robust.",
                  "Los pesos son una decisión del equipo. Muévelos y mira cuánto cambia el ranking: si los primeros puestos se mantienen, la conclusión es robusta."))
        base = res["pesos"]
        cols = st.columns(6)
        nuevos = {k: cols[i].slider(crit(k), 0, 60, int(round(base[k])), key=f"peso_{k}") for i, k in enumerate(rk.CRITERIOS)}
        if sum(nuevos.values()) == 0:
            st.warning(t("Set at least one weight above zero.", "Pon al menos un peso por encima de cero."))
        else:
            r2 = ranking_cacheado(res["entrada"], {k: float(v) for k, v in nuevos.items()})
            cmp_ = r[["provincia", "posicion"]].merge(r2[["provincia", "posicion", "nota_topsis"]], on="provincia", suffixes=("_orig", "_nueva"))
            cmp_["cambio"] = cmp_["posicion_orig"] - cmp_["posicion_nueva"]
            st.dataframe(cmp_.sort_values("posicion_nueva").head(10).rename(
                columns={"provincia": t("Province", "Provincia"), "posicion_orig": t("Original position", "Posición original"),
                         "posicion_nueva": t("Position with your weights", "Posición con tus pesos"),
                         "nota_topsis": t("Score with your weights", "Nota con tus pesos"), "cambio": t("Change", "Cambio")}).round(1),
                hide_index=True, width="stretch")
    with st.expander(t("See the full ranking", "Ver el ranking completo")):
        vista = ranking_visible(r)
        st.dataframe(vista, hide_index=True, width="stretch", height=420)
        st.download_button(t("⬇️ Download CSV", "⬇️ Descargar CSV"), vista.to_csv(index=False).encode("utf-8"), "ranking_cpd.csv", "text/csv")


def pestana_provincia(res: dict, entrada: dict) -> None:
    r = res["ranking"]
    explica(t("Answers to the 8 questions of the brief for the province you choose (by default, the first one in the ranking). "
              "The traffic light summarizes each answer: 🟢 no problem, 🟡 caution, 🔴 high risk, 🔵 informational, ⚪ no data.",
              "Respuestas a las 8 preguntas del enunciado para la provincia que elijas (por defecto, la primera del ranking). "
              "El semáforo resume cada respuesta: 🟢 sin problema, 🟡 precaución, 🔴 riesgo alto, 🔵 informativo, ⚪ sin dato."))
    todas = sorted(pd.read_parquet(ROOT / "data" / "warehouse" / "parquet" / "dim_provincia.parquet")["provincia"])
    prov = st.selectbox(t("Province", "Provincia"), todas, index=todas.index(res["elegida"]), key="prov_sel")
    r2 = simular_cacheado(st.session_state["cpd_entrada"], prov, None, False, ia.idioma()) if prov != res["elegida"] else res
    ev = r2["evaluacion"]
    if prov not in set(r["provincia"]):
        st.warning(t(f"{prov} is not in the ranking because of missing data; what can be computed is shown.",
                     f"{prov} no está en el ranking por falta de datos; se muestra lo que se puede calcular."))
    (c1, c2), (c3, c4) = st.columns(2), st.columns(2)
    en, ag, rt, mc = ev["energia"], ev["agua"], ev["rentabilidad"], ev["montecarlo"]
    c1.metric(t("Annual consumption", "Consumo anual"), f"{sim.es(ev['consumo_mwh'] / 1000, 0)} GWh")
    c1.caption(t(f"Effective PUE {sim.es(ev['pue_efectivo'], 2)}", f"PUE efectivo {sim.es(ev['pue_efectivo'], 2)}"))
    c2.metric(t("Share of demand", "Cuota de la demanda"), sim.pct(sim.es(en["cuota_pct"], 1)) if en["cuota_pct"] is not None else t("no data", "sin dato"))
    c2.caption(t(f"Verdict: {veredicto_txt(en['veredicto'])}", f"Veredicto: {veredicto_txt(en['veredicto'])}"))
    c3.metric(t("Water", "Agua"), t(f"{sim.es(ag['litros_dia'], 0)} L/day", f"{sim.es(ag['litros_dia'], 0)} L/día"))
    c3.caption(t(f"Water risk: {riesgo_txt(ag['riesgo']).lower()}", f"Riesgo hídrico: {riesgo_txt(ag['riesgo']).lower()}"))
    c4.metric(t("Median ROI", "ROI mediano"), sim.pct(sim.es(100 * mc["roi_p50"], 0)))
    c4.caption(t(f"Probability of positive NPV: {sim.pct(sim.es(100 * mc['prob_van_positivo'], 0))}",
                 f"Probabilidad de VAN positivo: {sim.pct(sim.es(100 * mc['prob_van_positivo'], 0))}"))
    semaforos(r2["respuestas"])

    st.subheader(t("Charts", "Gráficos"))
    st.caption(t("The 10-year demand figures are scenarios (low, base, high), not a validated forecast. The dotted lines mark the 2% and 5% thresholds.",
                 "Las cifras de demanda a 10 años son escenarios (bajo, base, alto), no una previsión validada. Las líneas de puntos marcan los umbrales del 2 % y el 5 %."))
    g1, g2 = st.columns(2)
    fila = r[r["provincia"] == prov]
    if len(fila):
        notas = [float(fila.iloc[0][f"nota_{c}"]) for c in rk.CRITERIOS]
        med = [float(r[f"nota_{c}"].median()) for c in rk.CRITERIOS]
        nombres = [crit(c) for c in rk.CRITERIOS]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=notas + notas[:1], theta=nombres + nombres[:1], fill="toself", name=prov))
        fig.add_trace(go.Scatterpolar(r=med + med[:1], theta=nombres + nombres[:1], name=t("Median of the provinces", "Mediana de las provincias"),
                                      line=dict(dash="dash")))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1])), title=t("Scores by criterion", "Notas por criterio"), height=400,
                          margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.1))
        with g1:
            ia.grafico(fig)
    e = r2["entrada"]
    fl = f.flujos_caja(e["potencia_ti_mw"], ev["opex"]["total"], e["inversion_eur"], e["vida_util_anios"])
    acum = -e["inversion_eur"] + fl.cumsum()
    fig = go.Figure(go.Scatter(x=list(range(0, len(fl) + 1)), y=[-e["inversion_eur"] / 1e6] + list(acum / 1e6), mode="lines+markers"))
    fig.add_hline(y=0, line_dash="dash")
    fig.update_layout(title=t("Cumulative cash flow (M€)", "Flujo de caja acumulado (M€)"), xaxis_title=t("Year", "Año"), yaxis_title="M€",
                      height=400, margin=dict(t=50, b=10))
    with g2:
        ia.grafico(fig)

    pv = ev.get("prevision_demanda")
    if pv is not None and len(pv):
        g3, g4 = st.columns(2)
        fig = go.Figure()
        for clave, color in (("alto", "#d64545"), ("base", "#1f77b4"), ("bajo", "#2e9e5b")):
            fig.add_trace(go.Scatter(x=pv["anio"], y=pv[f"demanda_{clave}_mwh"] / 1e6, name=esc(clave), line=dict(color=color)))
        fig.update_layout(title=t("Province demand (TWh)", "Demanda de la provincia (TWh)"), xaxis_title=t("Year", "Año"), yaxis_title="TWh", height=360,
                          margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.2))
        with g3:
            ia.grafico(fig)
        fig = go.Figure()
        for clave, color in (("alto", "#d64545"), ("base", "#1f77b4"), ("bajo", "#2e9e5b")):
            fig.add_trace(go.Scatter(x=pv["anio"], y=100 * ev["consumo_mwh"] / pv[f"demanda_{clave}_mwh"],
                                     name=t(f"{esc(clave)} demand", f"demanda {esc(clave)}"), line=dict(color=color)))
        cfg = f.cargar_config()["energia"]
        fig.add_hline(y=cfg["umbral_cuota_viable_pct"], line_dash="dot", annotation_text=t("2%", "2 %"))
        fig.add_hline(y=cfg["umbral_cuota_alto_pct"], line_dash="dot", annotation_text=t("5%", "5 %"))
        fig.update_layout(title=t("Data center share of demand (%)", "Cuota de la demanda del centro de datos (%)"), xaxis_title=t("Year", "Año"),
                          yaxis_title="%", height=360, margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.2))
        with g4:
            ia.grafico(fig)
    st.caption(t(f"Monte Carlo ({mc['n']:,} simulations): ROI between {sim.pct(sim.es(100 * mc['roi_p10'], 0))} (P10) and {sim.pct(sim.es(100 * mc['roi_p90'], 0))} (P90); "
                 f"median NPV {sim.eur(mc['van_p50'])}. Net emissions: {sim.es(ev['emisiones_netas_t'], 0)} t CO₂/year.",
                 f"Monte Carlo ({sim.es(mc['n'], 0)} simulaciones): ROI entre {sim.pct(sim.es(100 * mc['roi_p10'], 0))} (P10) y {sim.pct(sim.es(100 * mc['roi_p90'], 0))} (P90); "
                 f"VAN mediano {sim.eur(mc['van_p50'])}. Emisiones netas: {sim.es(ev['emisiones_netas_t'], 0)} t CO₂/año."))


def pestana_comparar(res: dict, entrada: dict) -> None:
    explica(t("Compare with figures side by side: (1) the best-ranked provinces for your data center and (2) two versions of the data center in the same province "
              "(for example, air versus evaporative) to see the effect on water, cost and return.",
              "Compara con cifras lado a lado: (1) las provincias mejor clasificadas para tu centro de datos y (2) dos versiones del centro de datos en la misma provincia "
              "(por ejemplo, aire frente a evaporativa) para ver el efecto en agua, coste y rentabilidad."))
    st.subheader(t("1. The best provinces, evaluated in depth", "1. Las mejores provincias, evaluadas a fondo"))
    tabla = comparacion_visible(sim.tabla_comparacion(res["recomendadas"], res["ranking"]))
    st.dataframe(tabla, hide_index=True, width="stretch")
    col_opex = next(c for c in tabla.columns if "OPEX" in c)
    fig = px.bar(tabla, x=tabla.columns[0], y=col_opex, title=t("Annual operating cost (M€)", "Coste operativo anual (M€)"),
                 labels={col_opex: t("M€/year", "M€/año")})
    ia.grafico(fig)

    st.subheader(t("2. Two versions of the data center in the same province", "2. Dos versiones del centro de datos en la misma provincia"))
    prov = st.selectbox(t("Province", "Provincia"), res["ranking"]["provincia"].tolist(), key="cmp_prov")
    a = res["entrada"]
    c1, c2 = st.columns(2)
    c1.markdown(t("**A (current):** ", "**A (actual):** ") + f"{sim.es(a['potencia_ti_mw'], 0)} MW · {etiqueta_refrigeracion(a['refrigeracion'])} · PUE {sim.es(a['pue'], 2)}")
    with c2:
        refri_b = st.selectbox(t("B: cooling", "B: refrigeración"), sim.REFRIGERACIONES,
                               sim.REFRIGERACIONES.index("aire" if a["refrigeracion"] != "aire" else "evaporativa"), format_func=fmt_refri())
        pue_b = st.slider(t("B: PUE", "B: PUE"), 1.05, 2.0, float(a["pue"]), 0.05, key="pue_b")
        precio_b = st.selectbox(t("B: energy price", "B: precio de la energía"), sim.ESCENARIOS_PRECIO, sim.ESCENARIOS_PRECIO.index(a["escenario_precio"]),
                                key="precio_b", format_func=fmt_precio())
    comp = comparar_cacheado({t("A (current)", "A (actual)"): a, "B": {**a, "refrigeracion": refri_b, "pue": pue_b, "escenario_precio": precio_b}}, prov)
    st.dataframe(comparacion_visible(comp), hide_index=True, width="stretch")


def pestana_supuestos() -> None:
    explica(t("All the numbers that do not come from a data source are assumptions and live in `modelos/config_supuestos.toml`. "
              "You can see them here; change them in the file and they apply everywhere.",
              "Todos los números que no vienen de una fuente de datos son supuestos y están en `modelos/config_supuestos.toml`. "
              "Aquí los puedes ver; cámbialos en el fichero y se aplican en todas partes."))
    cfg = f.cargar_config()
    bloques = BLOQUES_ES if ia.idioma() == "es" else BLOQUES_EN
    for bloque in ("simulador", "energia", "agua", "economico", "emisiones"):
        with st.expander(t(f"Assumptions for “{bloques[bloque]}”", f"Supuestos de «{bloques[bloque]}»"), expanded=bloque == "simulador"):
            st.dataframe(pd.DataFrame({t("parameter", "parámetro"): list(cfg[bloque]), t("value", "valor"): [str(v) for v in cfg[bloque].values()]}),
                         hide_index=True, width="stretch")
    st.subheader(t("Limitations worth knowing", "Limitaciones que conviene conocer"))
    st.markdown(t("""
- The ranking is **provincial**: a municipality inherits its province's score (climate, land, fiber and water do not exist at municipal level).
- Provincial demand is the national demand times a fixed coefficient (≈ population): it is not a per-province measurement.
- **There is no data on grid capacity, substations or regulatory risk**: what is measured is the data center's share of demand, not the real capacity.
- Revenues (price and occupancy) and costs (staff, maintenance, water) are assumptions: the ROI is for **comparing** options, not a forecast.
- These do not enter the formulas: Tier, m², racks, rooms, own solar or wind power, latency (they are only informative or unused).
- The 10-year forecast is made of **scenarios** (low, base, high) with declared assumptions, not a validated prediction.
- 45 of 52 provinces enter the ranking: Girona, Bizkaia, Baleares, Canarias, Ceuta and Melilla are missing for lack of data.""", """
- El ranking es **provincial**: un municipio hereda la nota de su provincia (el clima, el suelo, la fibra y el agua no existen a nivel municipal).
- La demanda provincial es la demanda nacional por un coeficiente fijo (≈ población): no es una medición por provincia.
- **No hay datos de capacidad de red, subestaciones ni riesgo regulatorio**: lo que se mide es la cuota de la demanda del centro de datos, no la capacidad real.
- Los ingresos (precio y ocupación) y los costes (personal, mantenimiento, agua) son supuestos: el ROI sirve para **comparar** opciones, no es una previsión.
- Estos datos no entran en las fórmulas: Tier, m², racks, salas, energía solar o eólica propia y latencia (solo son informativos o no se usan).
- La previsión a 10 años son **escenarios** (bajo, base, alto) con supuestos declarados, no una predicción validada.
- 45 de las 52 provincias entran en el ranking: faltan Girona, Bizkaia, Baleares, Canarias, Ceuta y Melilla por falta de datos."""))


# ----------------------------------------------------------------------------------------------- páginas
def simulador() -> None:
    """Página «Simulador». El motor redacta sus textos en el idioma de la sesión."""
    with sim.en_idioma(ia.idioma()):
        _simulador()


def _simulador() -> None:
    st.header(t("🧪 Data center simulator", "🧪 Simulador de centros de datos"))
    explica(t("Describe the data center in the sidebar (on the left) and press **Calculate**: you get the province ranking, "
              "the detail of each one (energy, water, cost, ROI) and the scenario comparison. Whatever you leave out is filled in with declared assumptions.",
              "Describe el centro de datos en la barra lateral (a la izquierda) y pulsa **Calcular**: obtienes el ranking de provincias, "
              "el detalle de cada una (energía, agua, coste, ROI) y la comparación de escenarios. Lo que dejes sin rellenar se completa con supuestos declarados."))
    parcial = formulario()
    try:
        with st.spinner(t("Computing the ranking and evaluating the top provinces…", "Calculando el ranking y evaluando las mejores provincias…")):
            res = simular_cacheado(parcial, None, None, True, ia.idioma())
    except ValueError as exc:
        st.error(str(exc))
        return
    entrada = res["entrada"]
    t1, t2, t3, t4 = st.tabs([t("🏆 Ranking", "🏆 Ranking"), t("📍 One province (8 questions)", "📍 Una provincia (8 preguntas)"),
                              t("⚖️ Compare", "⚖️ Comparar"), t("📚 Assumptions and limits", "📚 Supuestos y límites")])
    with t1:
        pestana_ranking(res, entrada)
    with t2:
        pestana_provincia(res, entrada)
    with t3:
        pestana_comparar(res, entrada)
    with t4:
        pestana_supuestos()


def dashboard_modelos() -> None:
    """Página «Dashboard de modelos». El motor redacta sus textos en el idioma de la sesión."""
    with sim.en_idioma(ia.idioma()):
        _dashboard_modelos()


def _dashboard_modelos() -> None:
    st.header(t("📊 Model dashboard (Phase 5)", "📊 Panel de modelos (Fase 5)"))
    explica(t("Results of the models that do not depend on the data center: the 10-year electricity demand forecast, the trends, the ranking validation "
              "and the cross-check with trained models. Use it to see where the simulator's numbers come from.",
              "Resultados de los modelos que no dependen del centro de datos: la previsión de demanda eléctrica a 10 años, las tendencias, la validación del ranking "
              "y el contraste con modelos entrenados. Sirve para ver de dónde salen los números del simulador."))
    t1, t2, t3, t4 = st.tabs([t("⚡ 10-year demand", "⚡ Demanda a 10 años"), t("📈 Trends", "📈 Tendencias"),
                              t("✅ Ranking validation", "✅ Validación del ranking"), t("🤖 Check with models", "🤖 Contraste con modelos")])
    with t1:
        anual = leer_analisis("prevision_demanda_anual")
        explica(t("Scenarios for peninsular electricity demand: **base** (Prophet with a flat trend, chosen for parsimony after comparing it with 7 other models), "
                  "**low** and **high** (growth assumptions of −0.5% and +2% per year). They are scenarios, not a validated 10-year forecast.",
                  "Escenarios de la demanda eléctrica peninsular: **base** (Prophet con tendencia plana, elegido por parsimonia tras compararlo con otros 7 modelos), "
                  "**bajo** y **alto** (supuestos de crecimiento de −0,5 % y +2 % al año). Son escenarios, no una previsión a 10 años validada."))
        fig = go.Figure()
        series = (("twh_alto", t("High (+2%/year)", "Alto (+2 %/año)"), "#d64545"), ("twh_base", t("Base (Prophet)", "Base (Prophet)"), "#1f77b4"),
                  ("twh_bajo", t("Low (−0.5%/year)", "Bajo (−0,5 %/año)"), "#2e9e5b"),
                  ("twh_ref_prophet_flexible", t("Reference: flexible Prophet", "Referencia: Prophet flexible"), "#999999"))
        for col, nombre, color in series:
            fig.add_trace(go.Scatter(x=anual["anio"], y=anual[col], name=nombre, line=dict(color=color, dash="dot" if "flexible" in col else "solid")))
        fig.add_hline(y=float(anual["twh_hist_2025"].iloc[0]), line_dash="dash", annotation_text=t("2025 actual", "2025 real"))
        fig.update_layout(xaxis_title=t("Year", "Año"), yaxis_title=t("TWh/year", "TWh/año"), height=420, margin=dict(t=20, b=10))
        ia.grafico(fig)
        d1, d2 = st.columns(2)
        diaria = leer_analisis("prevision_demanda_diaria")
        with d1:
            ia.grafico(px.line(diaria.head(365), x="ds", y="demanda_base_mw", title=t("First year of the forecast (daily MW, base)", "Primer año de la previsión (MW diarios, base)"),
                               labels={"ds": t("Date", "Fecha"), "demanda_base_mw": "MW"}))
        bt = leer_analisis("prevision_demanda_backtest").groupby("modelo")[["MAE_MW", "MASE"]].mean().sort_values("MAE_MW").round(2).reset_index()
        bt["modelo"] = bt["modelo"].map(lambda m: traducir(m, MODELOS_EN))
        d2.markdown(t("**Model comparison** (mean error in 2023-2025, training only on the past)",
                      "**Comparación de modelos** (error medio en 2023-2025, entrenando solo con el pasado)"))
        d2.dataframe(bt.rename(columns={"modelo": t("Model", "Modelo"), "MAE_MW": "MAE (MW)"}), hide_index=True, width="stretch")
        st.caption(t("MAE = mean error in MW. MASE < 1 = better than repeating the same day of the previous year.",
                     "MAE = error medio en MW. MASE < 1 = mejor que repetir el mismo día del año anterior."))
    with t2:
        tend = leer_analisis("tendencias_provincia")
        explica(t("Slope of each variable by province (Theil-Sen) with its reliability (Mann-Kendall). **With only 4-7 yearly points, most "
                  "trends are indicative or inconclusive**: that is why they only weigh 20% in the ranking.",
                  "Pendiente de cada variable por provincia (Theil-Sen) con su fiabilidad (Mann-Kendall). **Con solo 4-7 puntos anuales, la mayoría "
                  "de las tendencias son orientativas o no concluyentes**: por eso solo pesan un 20 % en el ranking."))
        etiqueta_tend = (lambda k: k) if ia.idioma() == "es" else (lambda k: TENDENCIAS_EN.get(k, k))
        var = st.selectbox(t("Variable", "Variable"), sorted(tend["etiqueta"].unique(), key=etiqueta_tend), format_func=etiqueta_tend)
        sel = tend[tend["etiqueta"] == var].sort_values("pendiente_rel_pct_anual")
        if ia.idioma() == "en":
            sel = sel.assign(fiabilidad=sel["fiabilidad"].map(lambda k: FIABILIDAD_EN.get(k, k)))
            colores = {FIABILIDAD_EN[k]: v for k, v in COLOR_FIABILIDAD_ES.items()}
        else:
            colores = COLOR_FIABILIDAD_ES
        fig = px.bar(sel, x="provincia", y="pendiente_rel_pct_anual", color="fiabilidad",
                     labels={"pendiente_rel_pct_anual": t("% change per year", "% de cambio al año"), "provincia": "", "fiabilidad": t("Reliability", "Fiabilidad")},
                     color_discrete_map=colores)
        fig.update_layout(height=420, margin=dict(t=20, b=10))
        ia.grafico(fig)
    with t3:
        explica(t("Since there is no “correct” viability answer, it is validated in two ways: (1) **sensitivity** — what happens if the weights are changed; "
                  "(2) **coherence** — whether the ranking resembles where data centers already are (AUC: 0.5 = chance, 1 = matches completely).",
                  "Como no existe una respuesta «correcta» de viabilidad, se valida de dos maneras: (1) **sensibilidad**: qué pasa si se cambian los pesos; "
                  "(2) **coherencia**: si el ranking se parece a dónde ya hay centros de datos (AUC: 0,5 = azar, 1 = coincide por completo)."))
        res_s = leer_analisis("ranking_sensibilidad_resumen").set_index("medida")["valor"]
        k1, k2, k3 = st.columns(3)
        k1.metric(t("Mean correlation with random weights", "Correlación media con pesos aleatorios"), sim.es(res_s["spearman_medio"], 2))
        k2.metric(t("Top-10 stability", "Estabilidad del top 10"), sim.pct(sim.es(100 * res_s["estabilidad_top10_base"], 0)))
        diag = leer_analisis("ranking_diagnostico")
        k3.metric(t("AUC of the final score vs existing data centers", "AUC de la nota final frente a los centros de datos existentes"),
                  sim.es(float(diag.loc[diag["medida"] == "Nota final TOPSIS", "auc_vs_cpds"].iloc[0]), 2))
        v1, v2 = st.columns(2)
        top10 = leer_analisis("ranking_sensibilidad_top10")
        with v1:
            ia.grafico(px.bar(top10, x="frecuencia_en_top10", y="provincia", orientation="h",
                              title=t("Times it appears in the top 10 (1,000 random weights)", "Veces que aparece en el top 10 (1.000 pesos aleatorios)"),
                              labels={"frecuencia_en_top10": t("Times in the top 10", "Veces en el top 10"), "provincia": ""})
                       .update_layout(yaxis=dict(autorange="reversed")))
        auc = diag[diag["medida"].str.startswith(("Nota final", "Solo criterio"))].assign(medida=lambda d: d["medida"].map(medida_txt))
        with v2:
            ia.grafico(px.bar(auc, x="auc_vs_cpds", y="medida", orientation="h",
                              title=t("Does it resemble where data centers already are? (AUC)", "¿Se parece a dónde ya hay centros de datos? (AUC)"),
                              labels={"auc_vs_cpds": "AUC", "medida": ""}).add_vline(x=0.5, line_dash="dash"))
        st.markdown(t("**The ranking changes with the data center** (three example profiles)", "**El ranking cambia con el centro de datos** (tres perfiles de ejemplo)"))
        ej = leer_analisis("ranking_escenarios_ejemplo").round(2).copy()
        ej["perfil"] = ej["perfil"].map(lambda p: traducir(p, {"evaporativa": "evaporative", "aire": "air", "(ejemplo)": "(example)", "PUE 1,25": "PUE 1.25"}))
        ej["pesos"] = ej["pesos"].map(criterios_txt)
        st.dataframe(ej.rename(columns={"perfil": t("Profile", "Perfil"), "pesos": t("Weights", "Pesos"), "top5": "Top 5",
                                        "auc_vs_cpds": t("AUC vs existing data centers", "AUC frente a los centros de datos existentes")}),
                     hide_index=True, width="stretch")
    with t4:
        explica(t("Three models (logistic regression, Random Forest and XGBoost) are trained to predict “the province already has a data center”. **They do not decide the ranking: they cross-check it.** "
                  "With 14 provinces that have a data center, the results are a hint, not proof.",
                  "Se entrenan tres modelos (regresión logística, Random Forest y XGBoost) para predecir «la provincia ya tiene un centro de datos». **No deciden el ranking: lo contrastan.** "
                  "Con solo 14 provincias que tienen un centro de datos, los resultados son una pista, no una prueba."))
        met = leer_analisis("auditoria_cpd_metricas")
        vista = met[["modelo", "pr_auc", "roc_auc", "aciertos_en_las_14_primeras", "pr_auc_p5", "pr_auc_p95"]].round(2).copy()
        vista["modelo"] = vista["modelo"].map(lambda m: traducir(m, MODELOS_EN))
        st.dataframe(vista.rename(columns={"modelo": t("Model", "Modelo"), "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "pr_auc_p5": "PR-AUC (p5)",
                                           "pr_auc_p95": "PR-AUC (p95)",
                                           "aciertos_en_las_14_primeras": t("Data centers found", "Centros de datos encontrados")}),
                     hide_index=True, width="stretch")
        blq = leer_analisis("auditoria_cpd_importancias_bloque")
        fuentes = {"peso_ranking_pct": t("Weight in our ranking", "Peso en nuestro ranking"),
                   "importancia_rf_pct": t("Random Forest importance", "Importancia en Random Forest"),
                   "importancia_xgb_shap_pct": t("XGBoost importance", "Importancia en XGBoost")}
        largo = blq.melt(id_vars="bloque", var_name="fuente", value_name="porcentaje").replace(fuentes)
        bloques_modelo = {**{k: crit(k) for k in CRITERIOS_EN}, "sin criterio": t("No criterion", "Sin criterio")}
        largo["bloque"] = largo["bloque"].map(lambda b: bloques_modelo.get(b, b))
        ia.grafico(px.bar(largo, x="bloque", y="porcentaje", color="fuente", barmode="group",
                          title=t("What we say versus what distinguishes the provinces with data centers",
                                  "Lo que decimos frente a lo que distingue a las provincias con centros de datos"),
                          labels={"bloque": t("Block", "Bloque"), "porcentaje": "%", "fuente": t("Source", "Fuente")}))
        resumen = leer_analisis("auditoria_cpd_resumen").iloc[0]
        st.info(t(f"Provinces without a data center that most resemble those that have one: **{resumen['sin_cpd_mas_parecidas']}**. "
                  "Key finding: what most distinguishes the provinces with data centers is expensive land (the big cities), while our ranking rewards cheap land "
                  "because a new data center looks for low costs.",
                  f"Provincias sin centro de datos que más se parecen a las que lo tienen: **{resumen['sin_cpd_mas_parecidas']}**. "
                  "Hallazgo clave: lo que más distingue a las provincias con centros de datos es el suelo caro (las grandes ciudades), mientras que nuestro ranking "
                  "premia el suelo barato porque un centro de datos nuevo busca costes bajos."))
