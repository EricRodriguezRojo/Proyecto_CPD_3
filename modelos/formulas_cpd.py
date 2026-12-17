"""
Fase 5 · Paso 1 - Fórmulas de ingeniería del simulador de CPD.

Qué hace : funciones puras (sin estado) que convierten las características del CPD (potencia TI, PUE, refrigeración,
           inversión...) y los datos de una provincia en: consumo eléctrico, cuota sobre la demanda local, agua,
           riesgo hídrico, coste operativo (OPEX), VAN / TIR / payback / ROI, emisiones y un ROI probabilístico
           (Monte Carlo). NO se entrena ningún modelo: son fórmulas cuyos supuestos están en config_supuestos.toml.
Entrada  : modelos/config_supuestos.toml  y  data/warehouse/parquet/{analytic_provincia_features,
           fact_agua_provincia, fact_energia_horaria}.parquet
Salida   : diccionarios con los resultados (los usará el simulador, el chatbot y los dashboards).
Probar   : .venv\\Scripts\\python.exe modelos/formulas_cpd.py [provincia]
Requiere : numpy, pandas, pyarrow
"""
import sys
import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse" / "parquet"
CONFIG = Path(__file__).with_name("config_supuestos.toml")

# Entrada por defecto del simulador (ejemplo razonable de un CPD mediano).
ENTRADA_EJEMPLO = {
    "potencia_ti_mw": 20.0,        # potencia de los equipos informáticos
    "pue": 1.4,                    # PUE de diseño
    "refrigeracion": "evaporativa",  # aire | adiabatica | evaporativa | inmersion
    "wue": None,                   # L/kWh; si es None se usa el valor por defecto del tipo de refrigeración
    "inversion_eur": 200e6,        # inversión inicial
    "vida_util_anios": 15,
    "personal": 60,                # empleados
}


# --------------------------------------------------------------------------------------- carga de datos y config
@lru_cache(maxsize=1)
def cargar_config() -> dict:
    """Lee los supuestos de config_supuestos.toml (se cachea: un único acceso a disco)."""
    with open(CONFIG, "rb") as f:
        return tomllib.load(f)


@lru_cache(maxsize=1)
def precios_anuales() -> pd.Series:
    """Precio medio anual de la electricidad (€/MWh) 2020-2025, de fact_energia_horaria. Sirve para los escenarios."""
    h = pd.read_parquet(WH / "fact_energia_horaria.parquet", columns=["tiempo_key", "precio_energia_eur_mwh"])
    h["anio"] = h["tiempo_key"] // 10000
    return h.groupby("anio")["precio_energia_eur_mwh"].mean()


def escenarios_precio() -> dict:
    """Tres escenarios de precio: bajo = percentil 25, base = mediana, alto = percentil 75 de las medias anuales."""
    p = precios_anuales()
    return {"bajo": float(p.quantile(0.25)), "base": float(p.median()), "alto": float(p.quantile(0.75))}


def datos_provincia(nombre: str) -> dict:
    """Variables de una provincia que usan las fórmulas (demanda, clima, embalses). None si no hay dato."""
    a = pd.read_parquet(WH / "analytic_provincia_features.parquet")
    fila = a[a["provincia"].str.lower() == nombre.lower()]
    if fila.empty:
        raise ValueError(f"Province not found: {nombre}")
    f = fila.iloc[0]
    ag = pd.read_parquet(WH / "fact_agua_provincia.parquet")
    vol = ag.loc[ag["provincia_key"] == f["provincia_key"], "volumen_hm3"]
    nulo = lambda v: None if pd.isna(v) else float(v)  # noqa: E731
    return {"provincia": f["provincia"], "provincia_key": int(f["provincia_key"]), "demanda_anual_mwh": nulo(f["demanda_2025_mwh"]),
            "temp_media_c": nulo(f["temp_media_c"]), "embalses_pct_llenado": nulo(f["embalses_pct_llenado"]),
            "embalses_anomalia_pct": nulo(f["embalses_anomalia_pct"]),
            "volumen_embalsado_hm3": nulo(vol.iloc[0]) if len(vol) else None}


# --------------------------------------------------------------------------------------------------- energía
def pue_efectivo(pue_base: float, temp_media_c: float | None) -> float:
    """PUE ajustado al clima: sube 0,02 por cada °C de temperatura media sobre 15 °C (menos free cooling)."""
    c = cargar_config()["energia"]
    if temp_media_c is None:
        return pue_base
    return pue_base + c["pue_penalizacion_por_grado"] * max(0.0, temp_media_c - c["temp_referencia_c"])


def consumo_anual_mwh(potencia_ti_mw: float, pue: float, factor_carga: float | None = None) -> float:
    """Consumo total = potencia TI (MW) x PUE x horas del año x factor de carga."""
    c = cargar_config()["energia"]
    fc = c["factor_carga"] if factor_carga is None else factor_carga
    return potencia_ti_mw * pue * c["horas_anio"] * fc


def cuota_demanda(consumo_cpd_mwh: float, demanda_provincial_mwh: float | None) -> dict:
    """Peso del CPD sobre la demanda eléctrica anual de la provincia y veredicto según umbrales (2 % / 5 %)."""
    if not demanda_provincial_mwh:
        return {"cuota_pct": None, "veredicto": "sin dato"}
    c = cargar_config()["energia"]
    q = 100.0 * consumo_cpd_mwh / demanda_provincial_mwh
    v = "Viable" if q < c["umbral_cuota_viable_pct"] else ("Atención" if q <= c["umbral_cuota_alto_pct"] else "Alto impacto")
    return {"cuota_pct": q, "veredicto": v}


def proyeccion_cuota(provincia_key: int, consumo_cpd_mwh: float, anios=(2026, 2030, 2035)) -> dict | None:
    """Cuota del CPD sobre la demanda provincial PREVISTA (escenarios bajo/base/alto de modelos/prevision_demanda.py).
    Devuelve None si aún no se ha ejecutado la previsión o la provincia no tiene demanda repartida."""
    ruta = ROOT / "data" / "analysis" / "parquet" / "prevision_demanda_provincia_anual.parquet"
    if not ruta.exists():
        return None
    d = pd.read_parquet(ruta)
    d = d[(d["provincia_key"] == provincia_key) & (d["anio"].isin(anios))]
    if d.empty:
        return None
    return {int(r.anio): {esc: 100.0 * consumo_cpd_mwh / getattr(r, f"demanda_{esc}_mwh") for esc in ("bajo", "base", "alto")}
            for r in d.itertuples()}


# ------------------------------------------------------------------------------------------------------ agua
def wue_por_defecto(refrigeracion: str) -> float:
    """WUE típico (L/kWh TI) según el tipo de refrigeración: aire, adiabatica, evaporativa o inmersion."""
    return cargar_config()["agua"][f"wue_{refrigeracion}"]


def agua_anual_m3(potencia_ti_mw: float, wue: float, factor_carga: float | None = None) -> float:
    """Agua = WUE (L/kWh) x energía TI anual (kWh) / 1000 -> m3 al año."""
    c = cargar_config()["energia"]
    fc = c["factor_carga"] if factor_carga is None else factor_carga
    kwh_ti = potencia_ti_mw * 1000.0 * c["horas_anio"] * fc
    return wue * kwh_ti / 1000.0


def riesgo_hidrico(agua_m3: float, volumen_hm3: float | None, pct_llenado: float | None,
                   anomalia_pct: float | None) -> dict:
    """Presión = agua del CPD / volumen embalsado. Riesgo = nivel de presión, +1 si los embalses están bajos o en sequía."""
    c = cargar_config()["agua"]
    if not volumen_hm3:
        return {"presion_pct": None, "riesgo": "sin dato"}
    presion = 100.0 * agua_m3 / (volumen_hm3 * 1e6)
    nivel = 0 if presion < c["presion_baja_pct"] else (1 if presion <= c["presion_alta_pct"] else 2)
    agravante = (pct_llenado is not None and pct_llenado < c["llenado_critico_pct"]) or \
                (anomalia_pct is not None and anomalia_pct < c["anomalia_critica_pct"])
    nivel = min(2, nivel + (1 if agravante else 0))
    return {"presion_pct": presion, "riesgo": ["Bajo", "Medio", "Alto"][nivel], "embalses_bajos": bool(agravante)}


# ------------------------------------------------------------------------------------------------ economía
def opex_anual(consumo_mwh: float, precio_eur_mwh: float, agua_m3: float, personal: int, inversion_eur: float) -> dict:
    """OPEX = energía + agua + personal + mantenimiento (% de la inversión)."""
    e = cargar_config()["economico"]
    partes = {"energia": consumo_mwh * precio_eur_mwh, "agua": agua_m3 * e["tarifa_agua_eur_m3"],
              "personal": personal * e["coste_personal_eur_anio"],
              "mantenimiento": inversion_eur * e["mantenimiento_pct_capex"]}
    partes["total"] = sum(partes.values())
    return partes


def flujos_caja(potencia_ti_mw: float, opex_total: float, inversion_eur: float, vida_util: int,
                ocupacion: float | None = None, tarifa: float | None = None) -> np.ndarray:
    """Flujo de caja de cada año: ingresos (kW TI x ocupación x tarifa x 12) - OPEX, con rampa de ocupación."""
    e = cargar_config()["economico"]
    ocup = e["ocupacion_objetivo"] if ocupacion is None else ocupacion
    tar = e["tarifa_eur_kw_mes"] if tarifa is None else tarifa
    rampa = max(1, int(e["rampa_ocupacion_anios"]))
    anios = np.arange(1, vida_util + 1)
    ocup_t = ocup * np.minimum(1.0, anios / rampa)          # sube linealmente hasta la ocupación objetivo
    ingresos = potencia_ti_mw * 1000.0 * ocup_t * tar * 12.0
    return ingresos - opex_total


def van(flujos: np.ndarray, inversion_eur: float, tasa: float | None = None) -> float:
    """VAN = -inversión + suma de flujos descontados."""
    r = cargar_config()["economico"]["tasa_descuento"] if tasa is None else tasa
    t = np.arange(1, len(flujos) + 1)
    return float(-inversion_eur + np.sum(flujos / (1 + r) ** t))


def tir(flujos: np.ndarray, inversion_eur: float) -> float | None:
    """TIR por bisección: la tasa que hace el VAN = 0. None si no existe (no se recupera la inversión)."""
    if flujos.sum() <= inversion_eur:
        return None
    lo, hi = -0.5, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if van(flujos, inversion_eur, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def payback(flujos: np.ndarray, inversion_eur: float) -> float | None:
    """Años hasta recuperar la inversión (interpolando dentro del año). None si no se recupera en la vida útil."""
    acum = np.cumsum(flujos)
    idx = np.argmax(acum >= inversion_eur) if (acum >= inversion_eur).any() else None
    if idx is None:
        return None
    previo = acum[idx - 1] if idx > 0 else 0.0
    return float(idx + (inversion_eur - previo) / flujos[idx])


def roi_total(flujos: np.ndarray, inversion_eur: float) -> float:
    """ROI = (suma de flujos - inversión) / inversión."""
    return float((flujos.sum() - inversion_eur) / inversion_eur)


def emisiones_t(consumo_mwh: float) -> float:
    """Emisiones indirectas (t CO2/año) = MWh x factor de emisión del mix (supuesto)."""
    return consumo_mwh * cargar_config()["emisiones"]["factor_emision_t_mwh"]


# ------------------------------------------------------------------------------------------------ Monte Carlo
def monte_carlo_roi(entrada: dict, prov: dict) -> dict:
    """ROI probabilístico: simula precio de la energía (remuestreo de años reales), PUE, ocupación y tarifa.
    Devuelve percentiles del ROI y del VAN y la probabilidad de VAN > 0."""
    cfg = cargar_config()
    mc, e = cfg["monte_carlo"], cfg["economico"]
    rng = np.random.default_rng(mc["semilla"])
    n = mc["n_simulaciones"]
    precios = precios_anuales().to_numpy()
    wue = entrada["wue"] or wue_por_defecto(entrada["refrigeracion"])
    pue0 = pue_efectivo(entrada["pue"], prov.get("temp_media_c"))
    agua = agua_anual_m3(entrada["potencia_ti_mw"], wue)
    rois, vans = np.empty(n), np.empty(n)
    for i in range(n):
        precio = rng.choice(precios) * rng.uniform(0.9, 1.1)
        pue = rng.triangular(pue0 - mc["pue_variacion"], pue0, pue0 + mc["pue_variacion"])
        ocup = rng.triangular(mc["ocupacion_min"], e["ocupacion_objetivo"], mc["ocupacion_max"])
        tarifa = e["tarifa_eur_kw_mes"] * rng.uniform(1 - mc["tarifa_variacion_pct"], 1 + mc["tarifa_variacion_pct"])
        op = opex_anual(consumo_anual_mwh(entrada["potencia_ti_mw"], pue), precio, agua,
                        entrada["personal"], entrada["inversion_eur"])["total"]
        f = flujos_caja(entrada["potencia_ti_mw"], op, entrada["inversion_eur"], entrada["vida_util_anios"], ocup, tarifa)
        rois[i], vans[i] = roi_total(f, entrada["inversion_eur"]), van(f, entrada["inversion_eur"])
    q = lambda a, p: float(np.percentile(a, p))  # noqa: E731
    return {"roi_p10": q(rois, 10), "roi_p50": q(rois, 50), "roi_p90": q(rois, 90),
            "van_p10": q(vans, 10), "van_p50": q(vans, 50), "van_p90": q(vans, 90),
            "prob_van_positivo": float((vans > 0).mean()), "n": n}


# ---------------------------------------------------------------------------------------------- evaluación
def evaluar_cpd(entrada: dict, provincia: str, escenario_precio: str = "base") -> dict:
    """Evalúa un CPD en una provincia: energía, agua, impacto, coste, rentabilidad y riesgo (Monte Carlo)."""
    prov = datos_provincia(provincia)
    precio = escenarios_precio()[escenario_precio]
    pue = pue_efectivo(entrada["pue"], prov["temp_media_c"])
    consumo = consumo_anual_mwh(entrada["potencia_ti_mw"], pue)
    wue = entrada["wue"] or wue_por_defecto(entrada["refrigeracion"])
    agua = agua_anual_m3(entrada["potencia_ti_mw"], wue)
    op = opex_anual(consumo, precio, agua, entrada["personal"], entrada["inversion_eur"])
    fl = flujos_caja(entrada["potencia_ti_mw"], op["total"], entrada["inversion_eur"], entrada["vida_util_anios"])
    return {
        "provincia": prov["provincia"], "pue_efectivo": pue, "consumo_mwh": consumo, "precio_eur_mwh": precio,
        "energia": {**cuota_demanda(consumo, prov["demanda_anual_mwh"]),
                    "cuota_prevista_pct": proyeccion_cuota(prov["provincia_key"], consumo)},
        "agua": {"m3_anio": agua, "litros_dia": agua * 1000 / 365,
                 **riesgo_hidrico(agua, prov["volumen_embalsado_hm3"], prov["embalses_pct_llenado"],
                                  prov["embalses_anomalia_pct"])},
        "opex": op, "emisiones_t": emisiones_t(consumo),
        "rentabilidad": {"van": van(fl, entrada["inversion_eur"]), "tir": tir(fl, entrada["inversion_eur"]),
                         "payback_anios": payback(fl, entrada["inversion_eur"]),
                         "roi": roi_total(fl, entrada["inversion_eur"])},
        "montecarlo": monte_carlo_roi(entrada, prov),
    }


if __name__ == "__main__":
    nombre = sys.argv[1] if len(sys.argv) > 1 else "Segovia"
    r = evaluar_cpd(ENTRADA_EJEMPLO, nombre)
    print(f"Annual prices 2020-2025 (€/MWh): {precios_anuales().round(1).to_dict()}")
    print(f"Price scenarios: { {k: round(v, 1) for k, v in escenarios_precio().items()} }")
    import json
    print(json.dumps(r, indent=2, ensure_ascii=False, default=float))
