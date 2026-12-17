"""
Fase 5 · Paso 6a - Motor del simulador de CPD.

Qué hace : junta las piezas de los pasos 1-4 (fórmulas, previsión de demanda, ranking multicriterio) en una sola función
           `simular()`: recibe las características del CPD (aunque falten datos: se completan con supuestos declarados),
           calcula el ranking de provincias, evalúa a fondo las mejores (energía, agua, coste, ROI con Monte Carlo) y
           redacta las respuestas a las 8 preguntas del enunciado. Lo usan la página «Simulador» de Streamlit y el
           asistente (chatbot). NO entrena nada: todo son fórmulas y datos ya calculados.
Entrada  : modelos/config_supuestos.toml (sección [simulador]), data/warehouse/parquet/*, data/analysis/parquet/*
Salida   : diccionarios y DataFrames (ver `simular`); no escribe ficheros.
Probar   : .venv\\Scripts\\python.exe modelos/simulador.py [potencia_MW] [refrigeracion]
Requiere : pandas, numpy, pyarrow
Límites  : el ranking es PROVINCIAL (un municipio hereda la nota de su provincia); no hay datos de riesgo regulatorio ni de
           capacidad de red; Tier, m², racks y FV propia no entran en las fórmulas (ver docs).
"""
import contextvars
import difflib
import re
import sys
import unicodedata
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import formulas_cpd as f
import ranking_multicriterio as rk

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse" / "parquet"
ANALISIS = ROOT / "data" / "analysis" / "parquet"

# ------------------------------------------------------------------------------------------------ idioma
# Los textos que lee el usuario salen en inglés (por defecto) o en español. El idioma activo vive en una variable de contexto, así que
# varias sesiones de Streamlit pueden usar idiomas distintos a la vez sin pisarse. Se activa con `with en_idioma("es"): ...`
# (lo hace `Asistente.responder`); fuera de ese bloque todo sale en inglés, como antes.
IDIOMAS = ("en", "es")
IDIOMA_POR_DEFECTO = "en"
_IDIOMA = contextvars.ContextVar("idioma_cpd", default=IDIOMA_POR_DEFECTO)


@contextmanager
def en_idioma(idioma: str):
    """Mientras dura el bloque `with`, los textos del motor salen en `idioma` ('en' o 'es')."""
    if idioma not in IDIOMAS:
        raise ValueError(f"idioma desconocido: {idioma!r} (usa 'en' o 'es')")
    token = _IDIOMA.set(idioma)
    try:
        yield
    finally:
        _IDIOMA.reset(token)


def idioma_actual() -> str:
    return _IDIOMA.get()


def T(en: str, es_: str) -> str:
    """Elige el texto según el idioma activo: T('Water', 'Agua')."""
    return es_ if _IDIOMA.get() == "es" else en


REFRIGERACIONES = ["aire", "adiabatica", "evaporativa", "inmersion"]
ETIQUETA_REFRIGERACION = {"aire": "Air (free cooling)", "adiabatica": "Adiabatic", "evaporativa": "Evaporative (towers)",
                          "inmersion": "Liquid immersion"}      # texto que ve el usuario; el código interno sigue siendo aire/adiabatica/...
ETIQUETA_REFRIGERACION_ES = {"aire": "Aire (free cooling)", "adiabatica": "Adiabática", "evaporativa": "Evaporativa (torres)",
                             "inmersion": "Inmersión líquida"}   # lo mismo en español (se elige con el idioma de la web)
OBLIGATORIAS = ["potencia_ti_mw", "refrigeracion"]            # sin ellas no se puede simular
PREGUNTABLES = OBLIGATORIAS + ["pue", "inversion_eur"]        # las que pregunta el chatbot (las dos últimas admiten «no sé»)
ESCENARIOS_PRECIO = ["bajo", "base", "alto"]
ETIQUETA_PRECIO = {"bajo": "Low", "base": "Base", "alto": "High"}                                # idem para el escenario de precio
ETIQUETA_PRECIO_ES = {"bajo": "Bajo", "base": "Base", "alto": "Alto"}
VEREDICTO_EN = {"Viable": "Viable", "Atención": "Caution", "Alto impacto": "High impact"}        # veredicto de energía tal y como se muestra
RIESGO_EN = {"Bajo": "Low", "Medio": "Medium", "Alto": "High"}                                   # riesgo (agua, ambiental) tal y como se muestra


# ------------------------------------------------------------------------------------------------ formato
def _a_idioma(s: str) -> str:
    """'1,234.5' (formato inglés) -> '1.234,5' si el idioma activo es el español."""
    return s.translate(str.maketrans(",.", ".,")) if _IDIOMA.get() == "es" else s


def es(x: float, dec: int = 1) -> str:
    """Número en el formato del idioma activo: 1234.5 -> '1,234.5' (inglés) o '1.234,5' (español)."""
    return _a_idioma(f"{x:,.{dec}f}")


def pct(s: str) -> str:
    """Añade el signo de porcentaje a un número ya formateado: '5' -> '5%' (inglés) o '5 %' (español)."""
    return s + T("%", " %")


def eur(x: float) -> str:
    """Euros legibles: 1.2e9 -> '€1,200M', 2.5e5 -> '€250k'."""
    if abs(x) >= 1e6:
        return f"€{es(x / 1e6, 1 if abs(x) < 1e8 else 0)}M"
    return f"€{es(x / 1e3, 0)}k"


def limpio(x: float, dec: int = 1) -> str:
    """Como `es` pero sin ceros inútiles: 30.0 -> '30'; 1.30 -> '1.3' (o '1,3' en español); 2.5 -> '2.5'."""
    s = f"{x:,.{dec}f}"
    return _a_idioma(s.rstrip("0").rstrip(".") if "." in s else s)


def aprox(x: float) -> str:
    """Cifra redondeada a 2 cifras significativas para dar órdenes de magnitud: 75123 -> '75,000'."""
    return es(float(f"{x:.2g}"), 0)


def eur_llano(x: float) -> str:
    """Euros como se dicen en voz alta: 3e8 -> '300 million euros'; 1e6 -> '1 million euros'; 2.5e5 -> '250 thousand euros'."""
    if abs(x) >= 1e6:
        m = x / 1e6
        n = limpio(m, 0 if abs(m) >= 100 else 1)
        return T(f"{n} million euros", f"{n} millón de euros" if n == "1" else f"{n} millones de euros")
    return T(f"{limpio(x / 1e3, 0)} thousand euros", f"{limpio(x / 1e3, 0)} mil euros")


# Palabras de uso cotidiano para los resultados técnicos del motor
VEREDICTO_LLANO = {"Viable": "no problem", "Atención": "worth watching", "Alto impacto": "very high impact"}
REFRIGERACION_LLANA = {"aire": "air", "adiabatica": "adiabatic", "evaporativa": "evaporative", "inmersion": "liquid-immersion"}   # se usa como «{x} cooling»
PRECIO_LLANO = {"bajo": "low", "base": "medium", "alto": "high"}
CRITERIO_LLANO = {"energia": "electricity", "clima": "climate", "conectividad": "internet connection", "agua": "water",
                  "suelo": "land", "talento": "skilled workforce"}
# Mismas palabras en español. Se leen con las funciones de abajo (criterio, refrig_frase...), que eligen según el idioma activo.
VEREDICTO_LLANO_ES = {"Viable": "no hay problema", "Atención": "conviene vigilarlo", "Alto impacto": "impacto muy alto"}
REFRIGERACION_LLANA_ES = {"aire": "por aire", "adiabatica": "adiabática", "evaporativa": "evaporativa", "inmersion": "por inmersión líquida"}
PRECIO_LLANO_ES = {"bajo": "bajo", "base": "medio", "alto": "alto"}
CRITERIO_LLANO_ES = {"energia": "electricidad", "clima": "clima", "conectividad": "conexión a internet", "agua": "agua",
                     "suelo": "suelo", "talento": "mano de obra cualificada"}


def criterio(k: str) -> str:
    return (CRITERIO_LLANO_ES if _IDIOMA.get() == "es" else CRITERIO_LLANO)[k]


def refrig_frase(k: str) -> str:
    """'air cooling' / 'refrigeración por aire'."""
    return f"refrigeración {REFRIGERACION_LLANA_ES[k]}" if _IDIOMA.get() == "es" else f"{REFRIGERACION_LLANA[k]} cooling"


def precio_llano(k: str) -> str:
    return (PRECIO_LLANO_ES if _IDIOMA.get() == "es" else PRECIO_LLANO)[k]


def veredicto_llano(k: str) -> str:
    return (VEREDICTO_LLANO_ES if _IDIOMA.get() == "es" else VEREDICTO_LLANO).get(k, k)


def riesgo(k: str) -> str:
    """Riesgo (Bajo/Medio/Alto) tal y como se muestra: 'Low' en inglés; en español es el propio código."""
    return k if _IDIOMA.get() == "es" else RIESGO_EN.get(k, k)


def criterios_llanos(texto: str) -> str:
    """'conectividad, energia' -> 'conexión a internet, electricidad' (nombres de los criterios del ranking en lenguaje corriente)."""
    return re.sub(r"\b(" + "|".join(CRITERIO_LLANO) + r")\b", lambda m: criterio(m.group(1)), str(texto))


def normalizar(texto: str) -> str:
    """Minúsculas, sin acentos ni signos: 'A Coruña' -> 'a coruna'."""
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


# ------------------------------------------------------------------------------------------- entradas
def completar(parcial: dict) -> tuple[dict, list[str]]:
    """Valida la entrada y rellena lo que falte con los supuestos de [simulador]. Devuelve (entrada completa, lista de supuestos
    aplicados para contárselos al usuario). Lanza ValueError con un mensaje claro si algo es inválido o falta lo obligatorio."""
    cfg = f.cargar_config()["simulador"]
    e, supuestos = dict(parcial), []
    faltan = [k for k in OBLIGATORIAS if e.get(k) in (None, "")]
    if faltan:
        raise ValueError(T("Required data is missing: ", "Faltan datos obligatorios: ") + ", ".join(
            {"potencia_ti_mw": T("IT power", "potencia TI"), "refrigeracion": T("cooling", "refrigeración")}[k] for k in faltan))
    e["potencia_ti_mw"] = float(e["potencia_ti_mw"])
    if not cfg["potencia_minima_mw"] <= e["potencia_ti_mw"] <= cfg["potencia_maxima_mw"]:
        raise ValueError(T(f"IT power must be between {cfg['potencia_minima_mw']} and {cfg['potencia_maxima_mw']:.0f} MW.",
                           f"La potencia TI debe estar entre {cfg['potencia_minima_mw']} y {cfg['potencia_maxima_mw']:.0f} MW."))
    if e["refrigeracion"] not in REFRIGERACIONES:
        raise ValueError(T("Cooling must be one of (internal code and meaning): ", "La refrigeración debe ser una de (código interno y significado): ")
                         + ", ".join(f"{k} ({REFRIGERACION_LLANA[k]})" for k in REFRIGERACIONES))
    if e.get("pue") in (None, ""):
        e["pue"] = cfg["pue_defecto"]; supuestos.append(T(f"an efficiency (PUE) of {limpio(e['pue'], 2)}, which is typical", f"una eficiencia (PUE) de {limpio(e['pue'], 2)}, que es la habitual"))
    e["pue"] = float(e["pue"])
    if not cfg["pue_minimo"] <= e["pue"] <= cfg["pue_maximo"]:
        raise ValueError(T(f"PUE must be between {cfg['pue_minimo']} and {cfg['pue_maximo']}.", f"El PUE debe estar entre {cfg['pue_minimo']} y {cfg['pue_maximo']}."))
    if e.get("inversion_eur") in (None, ""):
        e["inversion_eur"] = e["potencia_ti_mw"] * cfg["inversion_por_mw_eur"]
        supuestos.append(T(f"an investment of {eur_llano(e['inversion_eur'])} ({limpio(cfg['inversion_por_mw_eur'] / 1e6, 0)} million per MW)",
                           f"una inversión de {eur_llano(e['inversion_eur'])} ({limpio(cfg['inversion_por_mw_eur'] / 1e6, 0)} millones por MW)"))
    if e.get("personal") in (None, ""):
        e["personal"] = max(1, round(e["potencia_ti_mw"] * cfg["personal_por_mw"]))
        supuestos.append(T(f"{e['personal']} employees ({limpio(cfg['personal_por_mw'], 0)} per MW)",
                           f"{e['personal']} empleados ({limpio(cfg['personal_por_mw'], 0)} por MW)"))
    if e.get("vida_util_anios") in (None, ""):
        e["vida_util_anios"] = cfg["vida_util_defecto_anios"]; supuestos.append(T(f"a useful life of {e['vida_util_anios']} years", f"una vida útil de {e['vida_util_anios']} años"))
    e["inversion_eur"], e["personal"], e["vida_util_anios"] = float(e["inversion_eur"]), int(e["personal"]), int(e["vida_util_anios"])
    e.setdefault("wue", None)
    e["trafico_pico_gbps"] = float(e.get("trafico_pico_gbps") or 0.0)
    e["renovable_pct"] = float(e.get("renovable_pct") or 0.0)
    if not 0 <= e["renovable_pct"] <= 100:
        raise ValueError(T("The % of renewable energy must be between 0 and 100.", "El % de energía renovable debe estar entre 0 y 100."))
    e["escenario_precio"] = e.get("escenario_precio") or "base"
    return e, supuestos


# ---------------------------------------------------------------------------------------------- ranking
def ranking_cpd(entrada: dict, pesos: dict | None = None) -> pd.DataFrame:
    """Ranking TOPSIS para el CPD (paso 4) + semáforos aproximados de energía y agua de cada provincia, para poder
    contestar «¿qué zonas tienen menos riesgo ambiental?» sin evaluar las 45 provincias a fondo."""
    r = rk.ranking(entrada, pesos)
    c = f.cargar_config()
    ce, ca = c["energia"], c["agua"]
    r["riesgo_energia"] = np.select([r["cuota_pct"] < ce["umbral_cuota_viable_pct"], r["cuota_pct"] <= ce["umbral_cuota_alto_pct"]],
                                    ["Viable", "Atención"], "Alto impacto")
    # Mismo criterio que `formulas_cpd.riesgo_hidrico`: nivel por presión sobre los embalses y +1 si los embalses están bajos o en sequía.
    # (Una versión anterior ignoraba el agravante y la tabla decía «Bajo» donde el detalle de la provincia decía «Medio».)
    emb = rk.datos_base()[["provincia_key", "embalses_pct_llenado", "embalses_anomalia_pct"]]
    r = r.merge(emb, on="provincia_key", how="left")
    nivel_agua = np.select([r["presion_pct"] < ca["presion_baja_pct"], r["presion_pct"] <= ca["presion_alta_pct"]], [0, 1], 2)
    agravante = (r["embalses_pct_llenado"] < ca["llenado_critico_pct"]) | (r["embalses_anomalia_pct"] < ca["anomalia_critica_pct"])
    r["riesgo_agua"] = np.array(["Bajo", "Medio", "Alto"])[np.minimum(2, nivel_agua + agravante.to_numpy().astype(int))]
    nivel = {"Viable": 0, "Atención": 1, "Alto impacto": 2, "Bajo": 0, "Medio": 1, "Alto": 2}
    peor = r[["riesgo_energia", "riesgo_agua"]].apply(lambda s: s.map(nivel)).max(axis=1)
    r["riesgo_ambiental"] = peor.map({0: "Bajo", 1: "Medio", 2: "Alto"})
    return r


# ---------------------------------------------------------------------------------------------- evaluación
@lru_cache(maxsize=1)
def _prevision_provincial() -> pd.DataFrame:
    ruta = ANALISIS / "prevision_demanda_provincia_anual.parquet"
    return pd.read_parquet(ruta) if ruta.exists() else pd.DataFrame()


def evaluar_provincia(entrada: dict, provincia: str) -> dict:
    """Evaluación a fondo (paso 1) de una provincia + emisiones netas de renovables + previsión de demanda provincial 2026-2035."""
    ev = f.evaluar_cpd(entrada, provincia, entrada.get("escenario_precio", "base"))
    ev["emisiones_netas_t"] = ev["emisiones_t"] * (1 - entrada.get("renovable_pct", 0.0) / 100)
    p = _prevision_provincial()
    key = f.datos_provincia(provincia)["provincia_key"]
    ev["prevision_demanda"] = p[p["provincia_key"] == key].reset_index(drop=True) if len(p) else pd.DataFrame()
    return ev


def _semaforo_energia(v: str) -> str:
    return {"Viable": "ok", "Atención": "atencion", "Alto impacto": "alto"}.get(v, "sin dato")


def _semaforo_agua(v: str) -> str:
    return {"Bajo": "ok", "Medio": "atencion", "Alto": "alto"}.get(v, "sin dato")


def resultado_roi(roi: float, gerundio: bool = False) -> str:
    """ROI (fracción) -> 'ganar 25 € por cada 100 € invertidos' / 'perder 40 € por cada 100 € invertidos'."""
    if _IDIOMA.get() == "es":
        verbo = ("ganando" if roi >= 0 else "perdiendo") if gerundio else ("ganar" if roi >= 0 else "perder")
        return f"{verbo} {es(abs(100 * roi), 0)} € por cada 100 € invertidos"
    verbo = ("earning" if roi >= 0 else "losing") if gerundio else ("earn" if roi >= 0 else "lose")
    return f"{verbo} €{es(abs(100 * roi), 0)} for every €100 invested"


def pct_agua(x: float) -> str:
    """Porcentaje pequeño dicho sin '0,00 %': 0.004 -> 'menos del 0,01 %'; 0.17 -> 'el 0,17 %'."""
    if _IDIOMA.get() == "es":
        return "menos del 0,01 %" if x < 0.01 else f"el {es(x, 2)} %"
    return "less than 0.01%" if x < 0.01 else f"{es(x, 2)}%"


def _equivalencias(ev: dict) -> tuple[str, str, str]:
    """(millones de kWh, hogares equivalentes, personas equivalentes) del consumo de electricidad y agua del CPD."""
    c = f.cargar_config()["simulador"]
    return (es(ev["consumo_mwh"] / 1000, 0), aprox(ev["consumo_mwh"] * 1000 / c["kwh_hogar_anio"]),
            aprox(ev["agua"]["litros_dia"] / c["litros_persona_dia"]))


def resumen_provincia(ev: dict, fila: pd.Series | None, r: pd.DataFrame, entrada: dict) -> dict:
    """Lo esencial de UNA provincia en lenguaje llano, calculado con SUS datos (para que el chat cuente una respuesta distinta por provincia).
    Devuelve {'veredicto': (nivel, texto), 'claves': texto, 'electricidad'|'agua'|'dinero': (nivel, texto)}; nivel = ok/atencion/alto/info/sin dato.
    El texto sale en el idioma activo (inglés por defecto; ver `en_idioma`)."""
    en, ag, op, re_, mc = ev["energia"], ev["agua"], ev["opex"], ev["rentabilidad"], ev["montecarlo"]
    kwh, hogares, personas = _equivalencias(ev)
    litros = es(ag["litros_dia"], 0)
    # electricidad
    base = T(f"It would use about {kwh} million kWh a year (about as much as {hogares} homes use)",
             f"Usaría unos {kwh} millones de kWh al año (lo que consumen unos {hogares} hogares)")
    if en["cuota_pct"] is None:
        elec = ("sin dato", base + T(", but we don't have this province's electricity consumption to compare it with.",
                                     ", pero no tenemos el consumo eléctrico de esta provincia para compararlo."))
    else:
        fut = (en.get("cuota_prevista_pct") or {}).get(2035)
        juicio = {"Viable": T("it shouldn't be a problem", "no debería ser un problema"),
                  "Atención": T("it's worth keeping an eye on", "conviene vigilarlo"),
                  "Alto impacto": T("it would be a very big impact", "sería un impacto muy grande")}[en["veredicto"]]
        elec = (_semaforo_energia(en["veredicto"]),
                T(f"{base}: {es(en['cuota_pct'], 1)}% more electricity than the province already consumes, so {juicio}.",
                  f"{base}: un {es(en['cuota_pct'], 1)} % más de electricidad de la que ya consume la provincia, así que {juicio}.")
                + (T(f" By 2035 it would be {es(fut['base'], 1)}%.", f" En 2035 sería el {es(fut['base'], 1)} %.") if fut else ""))
    # agua
    uso = T(f"It would use about {litros} liters of water a day (about as much as {personas} people use)",
            f"Usaría unos {litros} litros de agua al día (lo que gastan unas {personas} personas)")
    if ag["presion_pct"] is None:
        agua = ("sin dato", uso + T(", but we don't have reservoir data for this province.", ", pero no tenemos datos de embalses de esta provincia."))
    else:
        bajos = (T(" The reservoirs are low or there is a drought, and that raises the risk.",
                   " Los embalses están bajos o hay sequía, y eso aumenta el riesgo.") if ag.get("embalses_bajos") else "")
        agua = (_semaforo_agua(ag["riesgo"]),
                T(f"{uso}: over a year that would be {pct_agua(ag['presion_pct'])} of the water in the province's reservoirs. "
                  f"Risk of water shortage: {riesgo(ag['riesgo']).lower()}.{bajos}",
                  f"{uso}: en un año serían {pct_agua(ag['presion_pct'])} del agua de los embalses de la provincia. "
                  f"Riesgo de falta de agua: {riesgo(ag['riesgo']).lower()}.{bajos}"))
    # dinero
    niv = "ok" if mc["prob_van_positivo"] >= 0.7 else ("atencion" if mc["prob_van_positivo"] >= 0.4 else "alto")
    dinero = (niv, T(f"Running it would cost about {eur_llano(op['total'])} a year. The most typical result would be to {resultado_roi(mc['roi_p50'])} over "
                     f"{entrada['vida_util_anios']} years, but it only pays off in {es(100 * mc['prob_van_positivo'], 0)}% of the price and occupancy combinations I tried.",
                     f"Mantenerlo costaría unos {eur_llano(op['total'])} al año. Lo más habitual sería {resultado_roi(mc['roi_p50'])} a lo largo de "
                     f"{entrada['vida_util_anios']} años, pero solo sale rentable en el {es(100 * mc['prob_van_positivo'], 0)} % de las combinaciones de precio y ocupación que probé."))
    # puntos fuertes y débiles (del ranking) y frase de conclusión
    if fila is not None:
        debiles = criterios_llanos(fila["puntos_debiles"])
        plural = "," in debiles                                                # singular si es uno solo
        claves = T(f"Strengths: {criterios_llanos(fila['puntos_fuertes'])}. Weak point{'s' if plural else ''}: {debiles}.",
                   f"Puntos fuertes: {criterios_llanos(fila['puntos_fuertes'])}. {'Puntos débiles' if plural else 'Punto débil'}: {debiles}.")
    else:
        claves = T("It is not in the ranking because some data is missing.", "No está en el ranking porque faltan datos.")
    peor = max((elec[0], agua[0]), key=lambda n: {"ok": 0, "sin dato": 0, "atencion": 1, "alto": 2}.get(n, 0))
    quejas = []
    if elec[0] in ("atencion", "alto"):
        quejas.append(T("it would weigh quite heavily on the area's electricity", "pesaría bastante sobre la electricidad de la zona") if elec[0] == "atencion"
                      else T("it would weigh extremely heavily on the area's electricity", "pesaría muchísimo sobre la electricidad de la zona"))
    if agua[0] in ("atencion", "alto"):
        quejas.append(T(f"it has a {riesgo(ag['riesgo']).lower()} risk of water shortage", f"tiene un riesgo {riesgo(ag['riesgo']).lower()} de falta de agua"))
    if "sin dato" in (elec[0], agua[0]):
        quejas.append(T("electricity or water data is missing, so it can't be fully assessed", "faltan datos de electricidad o agua, así que no se puede evaluar del todo"))
    y = T(" and ", " y ")
    if peor == "alto":
        veredicto = ("alto", T("**Careful:** ", "**Ojo:** ") + y.join(quejas) + ".")
    elif quejas:
        veredicto = ("atencion", T("**Fits with reservations:** ", "**Encaja con reservas:** ") + y.join(quejas) + ".")
    else:
        veredicto = ("ok", T("**Fits well:** little impact on electricity and water.", "**Encaja bien:** poco impacto en electricidad y agua."))
    return {"veredicto": veredicto, "claves": claves, "electricidad": elec, "agua": agua, "dinero": dinero}


def respuestas(ev: dict, fila: pd.Series | None, r: pd.DataFrame, entrada: dict) -> list[dict]:
    """Las 8 preguntas del enunciado contestadas para una provincia: lista de {pregunta, respuesta, nivel}.
    nivel = ok / atencion / alto / info / sin dato (para pintar el semáforo). Texto en el idioma activo (ver `en_idioma`)."""
    en, ag, op, re_, mc = ev["energia"], ev["agua"], ev["opex"], ev["rentabilidad"], ev["montecarlo"]
    cfg, prov, out = f.cargar_config(), ev["provincia"], []

    resultado = resultado_roi

    # 1. Ranking
    q1 = T("Which municipalities fit best?", "¿Qué municipios son los más adecuados?")
    if fila is not None:
        top3 = ", ".join(r["provincia"].head(3))
        out.append({"pregunta": q1, "nivel": "info",
                    "respuesta": T(f"{prov} is #{int(fila['posicion'])} of {len(r)} provinces (score {es(fila['nota_topsis'])} out of 100). "
                                   f"Strengths: {criterios_llanos(fila['puntos_fuertes'])}. Weak points: {criterios_llanos(fila['puntos_debiles'])}. The top 3: {top3}. "
                                   "We compare provinces, not towns: a municipality inherits its province's score.",
                                   f"{prov} es la nº {int(fila['posicion'])} de {len(r)} provincias (nota {es(fila['nota_topsis'])} sobre 100). "
                                   f"Puntos fuertes: {criterios_llanos(fila['puntos_fuertes'])}. Puntos débiles: {criterios_llanos(fila['puntos_debiles'])}. Las 3 primeras: {top3}. "
                                   "Comparamos provincias, no municipios: un municipio hereda la nota de su provincia.")})
    else:
        out.append({"pregunta": q1, "nivel": "sin dato",
                    "respuesta": T(f"{prov} is not in the ranking because some data is missing (electricity consumption, reservoirs or land price).",
                                   f"{prov} no está en el ranking porque faltan datos (consumo eléctrico, embalses o precio del suelo).")})
    # 2. Impacto sobre recursos locales
    hogares = ev["consumo_mwh"] * 1000 / cfg["simulador"]["kwh_hogar_anio"]
    personas = ag["litros_dia"] / cfg["simulador"]["litros_persona_dia"]
    imp = T(f"It would use about {es(ev['consumo_mwh'] / 1000, 0)} million kWh of electricity a year (about what {aprox(hogares)} homes consume) "
            f"and about {es(ag['litros_dia'], 0)} liters of water a day (about what {aprox(personas)} people use).",
            f"Usaría unos {es(ev['consumo_mwh'] / 1000, 0)} millones de kWh de electricidad al año (lo que consumen unos {aprox(hogares)} hogares) "
            f"y unos {es(ag['litros_dia'], 0)} litros de agua al día (lo que gastan unas {aprox(personas)} personas).")
    extra_imp = ""
    if en["cuota_pct"] is not None:
        extra_imp = T(f" The electricity alone is equivalent to {es(en['cuota_pct'], 1)}% of everything the province consumes today.",
                      f" Solo la electricidad equivale al {es(en['cuota_pct'], 1)} % de todo lo que consume hoy la provincia.")
    out.append({"pregunta": T("What impact will the data center have on local resources?", "¿Qué impacto tendrá el CPD sobre los recursos locales?"),
                "nivel": "info", "respuesta": imp + extra_imp})
    # 3. Energía
    q3 = T("Is there enough energy available?", "¿Hay suficiente disponibilidad energética?")
    if en["cuota_pct"] is None:
        out.append({"pregunta": q3, "nivel": "sin dato",
                    "respuesta": T("We don't have this province's electricity consumption, so I can't compare. We also have no data on the grid's real capacity.",
                                   "No tenemos el consumo eléctrico de esta provincia, así que no puedo compararlo. Tampoco tenemos datos de la capacidad real de la red.")})
    else:
        fut = (en.get("cuota_prevista_pct") or {}).get(2035)
        extra = (T(f" Ten years from now (2035) it would be {es(fut['base'], 1)}% (between {es(fut['alto'], 1)}% and {es(fut['bajo'], 1)}% depending on how consumption evolves).",
                   f" Dentro de diez años (2035) sería el {es(fut['base'], 1)} % (entre el {es(fut['alto'], 1)} % y el {es(fut['bajo'], 1)} % según cómo evolucione el consumo).")
                 if fut else "")
        juicio = {"Viable": T("It shouldn't be a problem", "No debería ser un problema"),
                  "Atención": T("It's an amount worth keeping an eye on", "Es una cantidad que conviene vigilar"),
                  "Alto impacto": T("It would be a very big impact", "Sería un impacto muy grande")}[en["veredicto"]]
        out.append({"pregunta": q3, "nivel": _semaforo_energia(en["veredicto"]),
                    "respuesta": T(f"{juicio}: the data center would increase the electricity consumed in the province by {es(en['cuota_pct'], 1)}%.{extra} "
                                   "Note: this compares with current consumption; we don't know whether the area's electricity grid has real room to connect it (we don't have that data).",
                                   f"{juicio}: el CPD aumentaría el consumo eléctrico de la provincia en un {es(en['cuota_pct'], 1)} %.{extra} "
                                   "Nota: esto compara con el consumo actual; no sabemos si la red eléctrica de la zona tiene hueco real para conectarlo (no tenemos ese dato).")})
    # 4. Agua
    q4 = T("Is there a water risk?", "¿Hay riesgo hídrico?")
    if ag["presion_pct"] is None:
        out.append({"pregunta": q4, "nivel": "sin dato",
                    "respuesta": T("We don't have reservoir data for this province.", "No tenemos datos de embalses de esta provincia.")})
    else:
        bajo = (T(" Right now the reservoirs are low or there is a drought, so I have raised the risk one level.",
                  " Ahora mismo los embalses están bajos o hay sequía, así que he subido el riesgo un nivel.") if ag.get("embalses_bajos") else "")
        out.append({"pregunta": q4, "nivel": _semaforo_agua(ag["riesgo"]),
                    "respuesta": T(f"Risk of water shortage: {riesgo(ag['riesgo']).lower()}. Each year it would use {pct_agua(ag['presion_pct'])} of the water held in the "
                                   f"province's reservoirs.{bajo} With air or liquid-immersion cooling far less water is used.",
                                   f"Riesgo de falta de agua: {riesgo(ag['riesgo']).lower()}. Cada año usaría {pct_agua(ag['presion_pct'])} del agua almacenada en los "
                                   f"embalses de la provincia.{bajo} Con refrigeración por aire o por inmersión líquida se gasta mucha menos agua.")})
    # 5. Demanda a 10 años
    q5 = T("How will electricity demand evolve over the next 10 years?", "¿Cómo evolucionará la demanda eléctrica en los próximos 10 años?")
    pv = ev.get("prevision_demanda")
    if pv is not None and len(pv):
        a, b = pv.iloc[0], pv.iloc[-1]
        out.append({"pregunta": q5, "nivel": "info",
                    "respuesta": T(f"This is an estimate, not an exact prediction: the electricity consumed by {prov} would go from {es(a['demanda_base_mwh'] / 1e6, 2)} TWh in {int(a['anio'])} "
                                   f"to {es(b['demanda_base_mwh'] / 1e6, 2)} TWh in {int(b['anio'])} in the middle case (between {es(b['demanda_bajo_mwh'] / 1e6, 2)} and "
                                   f"{es(b['demanda_alto_mwh'] / 1e6, 2)} TWh depending on the scenario). It is calculated from the forecast for all of Spain, "
                                   "split according to each province's weight.",
                                   f"Es una estimación, no una predicción exacta: la electricidad que consume {prov} pasaría de {es(a['demanda_base_mwh'] / 1e6, 2)} TWh en {int(a['anio'])} "
                                   f"a {es(b['demanda_base_mwh'] / 1e6, 2)} TWh en {int(b['anio'])} en el caso intermedio (entre {es(b['demanda_bajo_mwh'] / 1e6, 2)} y "
                                   f"{es(b['demanda_alto_mwh'] / 1e6, 2)} TWh según el escenario). Se calcula a partir de la previsión para toda España, "
                                   "repartida según el peso de cada provincia.")})
    else:
        out.append({"pregunta": q5, "nivel": "sin dato",
                    "respuesta": T("We don't have this province's consumption, so I can't estimate how it will evolve.",
                                   "No tenemos el consumo de esta provincia, así que no puedo estimar cómo evolucionará.")})
    # 6. Coste de funcionamiento
    precio = ev["precio_eur_mwh"] / 10          # €/MWh -> céntimos de €/kWh
    p_llano = precio_llano(entrada.get("escenario_precio", "base"))
    out.append({"pregunta": T("What will the expected operating cost be?", "¿Cuál será el coste operativo esperado?"), "nivel": "info",
                "respuesta": T(f"Running it would cost about {eur_llano(op['total'])} a year. Electricity is the biggest item ({es(100 * op['energia'] / op['total'], 0)}%): "
                               f"{eur_llano(op['energia'])}. The rest is staff ({eur_llano(op['personal'])}), maintenance ({eur_llano(op['mantenimiento'])}) and water ({eur_llano(op['agua'])}). "
                               f"I assumed electricity at {es(precio, 1)} cents per kWh ({p_llano} price).",
                               f"Mantenerlo costaría unos {eur_llano(op['total'])} al año. La electricidad es la partida más grande ({es(100 * op['energia'] / op['total'], 0)} %): "
                               f"{eur_llano(op['energia'])}. El resto es personal ({eur_llano(op['personal'])}), mantenimiento ({eur_llano(op['mantenimiento'])}) y agua ({eur_llano(op['agua'])}). "
                               f"He supuesto la electricidad a {es(precio, 1)} céntimos por kWh (precio {p_llano}).")})
    # 7. Rentabilidad
    vida = entrada["vida_util_anios"]
    pb = ((T(f"the investment would be paid back in about {es(re_['payback_anios'], 0)} years", f"la inversión se recuperaría en unos {es(re_['payback_anios'], 0)} años"))
          if re_["payback_anios"] is not None
          else T(f"the investment would not be paid back within the {vida} years of useful life", f"la inversión no se recuperaría en los {vida} años de vida útil"))
    van_txt = (T(f"earning {eur_llano(re_['van'])}", f"ganar {eur_llano(re_['van'])}") if re_["van"] >= 0
               else T(f"losing {eur_llano(-re_['van'])}", f"perder {eur_llano(-re_['van'])}")) + T(" in today's money", " en dinero de hoy")
    niv = "ok" if mc["prob_van_positivo"] >= 0.7 else ("atencion" if mc["prob_van_positivo"] >= 0.4 else "alto")
    out.append({"pregunta": T("Will it pay off? (return on investment)", "¿Saldrá rentable? (retorno de la inversión, ROI)"), "nivel": niv,
                "corto": T(f"With the revenue we have assumed, the most typical result would be to {resultado(mc['roi_p50'])} over {vida} years, "
                           f"but the business only pays off in {es(100 * mc['prob_van_positivo'], 0)}% of the price and occupancy combinations I tried. "
                           "Ask me \"would it pay off?\" to see the details.",
                           f"Con los ingresos que hemos supuesto, lo más habitual sería {resultado(mc['roi_p50'])} a lo largo de {vida} años, "
                           f"pero el negocio solo sale rentable en el {es(100 * mc['prob_van_positivo'], 0)} % de las combinaciones de precio y ocupación que probé. "
                           "Pregúntame «¿saldría rentable?» para ver los detalles."),
                "respuesta": T(f"Without taking the passage of time into account, in the middle case it would end up {resultado(re_['roi'], True)} over "
                               f"{vida} years, and {pb}. But money received years from now is worth less than money today: counted that way, "
                               f"the result is equivalent to {van_txt}. Since the price of electricity, how full the center is and its efficiency can all vary, I tried "
                               f"thousands of combinations: by that same measure, the business pays off in only {es(100 * mc['prob_van_positivo'], 0)}% of them. "
                               f"The most typical result (without taking the passage of time into account) would be to {resultado(mc['roi_p50'])}; in the bad cases, to {resultado(mc['roi_p10'])}, "
                               f"and in the good ones, to {resultado(mc['roi_p90'])}. The revenue (what customers are charged and how full the center gets) is an "
                               "assumption of ours: it is for comparing options, not a business plan.",
                               f"Sin tener en cuenta el paso del tiempo, en el caso intermedio acabaría {resultado(re_['roi'], True)} a lo largo de "
                               f"{vida} años, y {pb}. Pero el dinero que se cobra dentro de años vale menos que el de hoy: contado así, "
                               f"el resultado equivale a {van_txt}. Como el precio de la electricidad, lo lleno que esté el centro y su eficiencia pueden variar, probé "
                               f"miles de combinaciones: con esa misma medida, el negocio sale rentable solo en el {es(100 * mc['prob_van_positivo'], 0)} % de ellas. "
                               f"El resultado más habitual (sin tener en cuenta el paso del tiempo) sería {resultado(mc['roi_p50'])}; en los casos malos, {resultado(mc['roi_p10'])}, "
                               f"y en los buenos, {resultado(mc['roi_p90'])}. Los ingresos (lo que se cobra a los clientes y lo lleno que esté el centro) son un "
                               "supuesto nuestro: sirven para comparar opciones, no son un plan de negocio.")})
    # 8. Riesgo regulatorio / ambiental
    menos = r[r["riesgo_ambiental"] == "Bajo"].head(5)["provincia"].tolist()
    amb = "Alto" if "alto" in (_semaforo_energia(en["veredicto"]), _semaforo_agua(ag["riesgo"])) else (
        "Medio" if "atencion" in (_semaforo_energia(en["veredicto"]), _semaforo_agua(ag["riesgo"])) else "Bajo")
    renov = entrada.get("renovable_pct", 0)
    co2 = es(ev["emisiones_netas_t"], 0)
    r_amb = riesgo(amb).lower()
    corto_cola = (T(f" (assuming {es(renov, 0)}% renewable energy).", f" (suponiendo un {es(renov, 0)} % de energía renovable).") if renov
                  else T(" (if the electricity is not renewable).", " (si la electricidad no es renovable)."))
    larga_cola = (T(f" (assuming {es(renov, 0)}% of the energy is renewable). ", f" (suponiendo que el {es(renov, 0)} % de la energía es renovable). ") if renov
                  else T(" (if the electricity is not renewable). ", " (si la electricidad no es renovable). "))
    out.append({"pregunta": T("Which areas have the least regulatory or environmental risk?", "¿Qué zonas tienen menos riesgo regulatorio o ambiental?"),
                "nivel": {"Bajo": "ok", "Medio": "atencion", "Alto": "alto"}[amb],
                "corto": T(f"Risk to the surroundings (electricity and water): {r_amb}. It would emit about {co2} tons of CO₂ a year",
                           f"Riesgo para el entorno (electricidad y agua): {r_amb}. Emitiría unas {co2} toneladas de CO₂ al año") + corto_cola,
                "respuesta": T(f"The risk to the surroundings (electricity and water) in {prov} is {r_amb}. It would emit about {co2} tons of CO₂ a year",
                               f"El riesgo para el entorno (electricidad y agua) en {prov} es {r_amb}. Emitiría unas {co2} toneladas de CO₂ al año") + larga_cola
                + (T(f"The provinces with the least risk for this data center: {', '.join(menos)}. ", f"Las provincias con menos riesgo para este CPD: {', '.join(menos)}. ") if menos
                   else T("No province has low risk for a data center of this size. ", "Ninguna provincia tiene riesgo bajo para un CPD de este tamaño. "))
                + T("We can't comment on permits and regulations: we have no data on each region's rules or on processing times.",
                    "No podemos opinar sobre permisos y normativa: no tenemos datos de las reglas de cada comunidad ni de los plazos de tramitación.")})
    return out


# ------------------------------------------------------------------------------------------------- simular
def simular(parcial: dict, provincia: str | None = None, top_n: int | None = None, pesos: dict | None = None,
            evaluar_top: bool = True) -> dict:
    """Función principal: de las características del CPD a las respuestas del enunciado.
    Devuelve {entrada, supuestos, pesos, ranking, elegida (nombre), evaluacion (de la elegida), respuestas, recomendadas}.
    `provincia` = None -> se analiza la primera del ranking. `evaluar_top` = False evita el Monte Carlo de las recomendadas."""
    entrada, supuestos = completar(parcial)
    n = top_n or f.cargar_config()["simulador"]["top_n"]
    r = ranking_cpd(entrada, pesos)
    elegida = provincia or r.iloc[0]["provincia"]
    ev = evaluar_provincia(entrada, elegida)
    fila = r[r["provincia"] == ev["provincia"]]
    resp = respuestas(ev, fila.iloc[0] if len(fila) else None, r, entrada)
    recomendadas = []
    if evaluar_top:
        for prov in r.head(n)["provincia"]:
            recomendadas.append(ev if prov == ev["provincia"] else evaluar_provincia(entrada, prov))
    return {"entrada": entrada, "supuestos": supuestos, "pesos": pesos or rk.ajustar_pesos(entrada), "ranking": r,
            "elegida": ev["provincia"], "evaluacion": ev, "respuestas": resp, "recomendadas": recomendadas}


# Etiquetas en inglés de las columnas de `tabla_comparacion` / `comparar_escenarios` (el código sigue leyendo los nombres originales: se aplican solo al MOSTRAR)
COLUMNAS_COMPARACION_EN = {"Provincia": "Province", "Posición": "Rank", "Consumo (GWh/año)": "Consumption (GWh/year)",
                           "Cuota demanda (%)": "Share of demand (%)", "Veredicto energía": "Energy verdict", "Agua (L/día)": "Water (L/day)",
                           "Riesgo hídrico": "Water risk", "OPEX (M€/año)": "OPEX (M€/year)", "ROI mediano (%)": "Median ROI (%)",
                           "P(VAN>0) (%)": "P(NPV>0) (%)", "Emisiones netas (t CO₂)": "Net emissions (t CO₂)", "Escenario": "Scenario"}


def etiquetar_comparacion(t: pd.DataFrame) -> pd.DataFrame:
    """Copia de la tabla de comparación lista para MOSTRAR en inglés: columnas renombradas y veredicto/riesgo traducidos (no modifica `t`)."""
    t = t.copy()
    for col, mapa in (("Veredicto energía", VEREDICTO_EN), ("Riesgo hídrico", RIESGO_EN)):
        if col in t:
            t[col] = t[col].map(lambda v: mapa.get(v, v))
    return t.rename(columns=COLUMNAS_COMPARACION_EN)


def tabla_comparacion(evaluaciones: list[dict], r: pd.DataFrame) -> pd.DataFrame:
    """Una fila por provincia evaluada con las cifras clave (para tablas y gráficos de comparación)."""
    filas = []
    for ev in evaluaciones:
        pos = r.loc[r["provincia"] == ev["provincia"], "posicion"]
        filas.append({"Provincia": ev["provincia"], "Posición": int(pos.iloc[0]) if len(pos) else None,
                      "Consumo (GWh/año)": ev["consumo_mwh"] / 1000, "Cuota demanda (%)": ev["energia"]["cuota_pct"],
                      "Veredicto energía": ev["energia"]["veredicto"], "Agua (L/día)": ev["agua"]["litros_dia"],
                      "Riesgo hídrico": ev["agua"]["riesgo"], "OPEX (M€/año)": ev["opex"]["total"] / 1e6,
                      "ROI mediano (%)": 100 * ev["montecarlo"]["roi_p50"], "P(VAN>0) (%)": 100 * ev["montecarlo"]["prob_van_positivo"],
                      "Emisiones netas (t CO₂)": ev["emisiones_netas_t"]})
    return pd.DataFrame(filas)


def comparar_escenarios(escenarios: dict[str, dict], provincia: str) -> pd.DataFrame:
    """Compara varios CPDs (p. ej. aire vs evaporativa) en la misma provincia. `escenarios` = {nombre: entrada parcial}."""
    evs = {}
    for nombre, parcial in escenarios.items():
        entrada, _ = completar(parcial)
        evs[nombre] = evaluar_provincia(entrada, provincia)
    t = tabla_comparacion(list(evs.values()), pd.DataFrame({"provincia": [], "posicion": []}))
    t.insert(0, "Escenario", list(evs))
    return t.drop(columns=["Provincia", "Posición"])


# ----------------------------------------------------------------------------------------- lugares
@lru_cache(maxsize=1)
def _lugares() -> tuple[pd.DataFrame, pd.DataFrame, dict, list]:
    prov = pd.read_parquet(WH / "dim_provincia.parquet")[["provincia_key", "provincia"]]
    prov["n_norm"] = prov["provincia"].map(normalizar)
    mun = pd.read_parquet(WH / "analytic_municipio_features.parquet",
                          columns=["cod_ine", "municipio", "provincia", "poblacion_total", "pct_estudios_superiores"])
    mun["_partes"] = mun["municipio"].map(lambda m: {normalizar(p) for p in str(m).split("/")} | {normalizar(m)})
    alias = {"la coruna": "A Coruña", "coruna": "A Coruña", "vizcaya": "Bizkaia", "guipuzcoa": "Gipuzkoa", "gerona": "Girona",
             "lerida": "Lleida", "orense": "Ourense", "tenerife": "Santa Cruz de Tenerife", "baleares": "Baleares",
             "islas baleares": "Baleares", "illes balears": "Baleares", "araba": "Álava", "alava": "Álava", "asturias": "Asturias"}
    todos = sorted({p for ps in mun["_partes"] for p in ps})        # todos los nombres normalizados (para tolerar erratas)
    return prov, mun, alias, todos


def nombres_provincia(texto: str) -> list[str]:
    """Provincias mencionadas en un texto libre (busca nombres completos como palabras enteras, la más larga primero)."""
    prov, _, alias, _ = _lugares()
    t = " " + normalizar(texto) + " "
    cand = {r.n_norm: r.provincia for r in prov.itertuples()} | {k: v for k, v in alias.items()}
    hallados = []
    for n in sorted(cand, key=len, reverse=True):
        if f" {n} " in t and cand[n] not in hallados and not any(n in normalizar(h) for h in hallados if normalizar(h) != n):
            hallados.append(cand[n])
    return hallados


# Nombres con los que la gente llama a una ciudad y que NO coinciden con el del INE (se detectó probando 61 ciudades conocidas).
ALIAS_MUNICIPIO = {"palma de mallorca": "palma", "vitoria": "vitoria gasteiz", "gasteiz": "vitoria gasteiz",
                   "hospitalet": "hospitalet de llobregat l", "l hospitalet": "hospitalet de llobregat l"}
# El INE guarda «Coruña, A» o «Ejido, El»: el artículo va detrás. Quien escribe «A Coruña» o «El Ejido» lo pone delante, así que se prueban las dos formas.
ARTICULOS = {"a", "o", "as", "os", "el", "la", "los", "las", "l", "els", "les", "sa", "es", "ses"}


def buscar_municipio(texto: str) -> dict:
    """Busca un municipio por nombre (admite 'Nombre, Provincia'). Devuelve {estado: ok|ambiguo|aproximado|no_encontrado, ...}."""
    _, mun, _, todos = _lugares()
    m = re.match(r"^(.*?)\s*(?:,|\()\s*([^,()]+?)\s*\)?$", texto.strip())
    nombre, prov = (m.group(1), m.group(2)) if m else (texto, None)
    n = ALIAS_MUNICIPIO.get(normalizar(nombre), normalizar(nombre))
    primera, _, resto = n.partition(" ")
    formas = [n] + ([f"{resto} {primera}"] if primera in ARTICULOS and resto else [])      # «el ejido» -> también «ejido el»
    hit = mun[mun["_partes"].map(lambda p: any(x in p for x in formas))]
    if prov:
        hit = hit[hit["provincia"].map(normalizar) == normalizar(prov)]
    if hit.empty and len(n) >= 6:                       # posible errata: se SUGIERE, no se usa sin confirmar
        cerca = difflib.get_close_matches(n, todos, n=1, cutoff=0.9)
        if cerca:
            sug = mun[mun["_partes"].map(lambda p: cerca[0] in p)].iloc[0]
            return {"estado": "aproximado", "sugerencia": f"{sug['municipio']} ({sug['provincia']})"}
    if hit.empty:
        return {"estado": "no_encontrado", "texto": texto}
    if len(hit) > 1:
        return {"estado": "ambiguo", "opciones": [f"{r.municipio} ({r.provincia})" for r in hit.itertuples()]}
    r = hit.iloc[0]
    return {"estado": "ok", "municipio": r["municipio"], "provincia": r["provincia"], "cod_ine": r["cod_ine"],
            "poblacion": None if pd.isna(r["poblacion_total"]) else int(r["poblacion_total"]),
            "pct_estudios_superiores": None if pd.isna(r["pct_estudios_superiores"]) else float(r["pct_estudios_superiores"])}


if __name__ == "__main__":
    pot = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    refri = sys.argv[2] if len(sys.argv) > 2 else "evaporativa"
    res = simular({"potencia_ti_mw": pot, "refrigeracion": refri}, top_n=3)
    print("Assumptions applied:", "; ".join(res["supuestos"]))
    print("Weights:", {k: round(v, 1) for k, v in res["pesos"].items()})
    print(res["ranking"][["posicion", "provincia", "nota_topsis", "riesgo_ambiental"]].head(5).to_string(index=False))
    for x in res["respuestas"]:
        print(f"\n[{x['nivel']}] {x['pregunta']}\n  {x['respuesta']}")
