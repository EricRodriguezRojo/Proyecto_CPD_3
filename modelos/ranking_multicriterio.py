"""
Fase 5 · Paso 4 - Ranking multicriterio (TOPSIS) de provincias para instalar un CPD.

Qué hace : puntúa cada provincia en 6 criterios (energía, clima, conectividad, agua, suelo, talento) de 0 a 1, les aplica
           unos pesos y calcula la nota final con TOPSIS (cercanía a la provincia ideal). NO se entrena: es una fórmula de
           decisión; los pesos son del equipo y el chatbot los ajusta según el CPD que pida el usuario.
           - Criterios que dependen del CPD: peso en la demanda local (energía) y presión sobre los embalses (agua).
           - Cada criterio con serie temporal = 80 % nivel actual + 20 % tendencia (solo si la tendencia es fiable).
           - Se comprueba con un análisis de sensibilidad de pesos y se compara con dónde ya hay CPDs (AUC).
Entrada  : data/warehouse/parquet/{analytic_provincia_features,fact_agua_provincia}.parquet,
           data/analysis/parquet/tendencias_provincia.parquet, modelos/config_supuestos.toml (sección [ranking])
Salida   : data/analysis/{csv,parquet}/ranking_{provincias,sensibilidad_criterios,escenarios_ejemplo,diagnostico}.*
Ejecutar : .venv\\Scripts\\python.exe modelos/ranking_multicriterio.py
Universo : las 45 provincias con todos los datos (sin demanda: Girona y las insulares/Ceuta/Melilla; sin embalses: Bizkaia).
Requiere : pandas, numpy, pyarrow, scipy
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

import formulas_cpd as f
from formulas_cpd import ENTRADA_EJEMPLO, cargar_config

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse" / "parquet"
OUT = ROOT / "data" / "analysis"

CRITERIOS = ["energia", "clima", "conectividad", "agua", "suelo", "talento"]
# criterio -> variables de NIVEL: (columna, ¿mayor es mejor?)  y variables de TENDENCIA: (variable en tendencias_provincia, ¿mayor es mejor?)
NIVEL = {"energia": [("cuota_pct", False)],
         "clima": [("temp_media_c", False), ("dias_calor_extremo_por_estacion_anio", False)],
         "conectividad": [("ftth_por_1000_hab", True)],
         "agua": [("presion_pct", False), ("embalses_pct_llenado", True)],
         "suelo": [("precio_suelo_eur_m2", False)],
         "talento": [("pct_estudios_superiores_prov_2024", True)]}
TENDENCIA = {"clima": [("temp_media_c", False), ("dias_calor_extremo", False)],
             "conectividad": [("penetracion_ftth_pct", True)],
             "suelo": [("precio_suelo_eur_m2", False)],
             "talento": [("pct_estudios_superiores", True)]}      # energía y agua no tienen serie temporal


# ------------------------------------------------------------------------------------------------ datos
def datos_base() -> pd.DataFrame:
    """Provincias con todos los datos necesarios (45) + volumen de embalses + tendencias (pendiente relativa y fiabilidad)."""
    a = pd.read_parquet(WH / "analytic_provincia_features.parquet")
    ag = pd.read_parquet(WH / "fact_agua_provincia.parquet")[["provincia_key", "volumen_hm3"]]
    a = a.merge(ag, on="provincia_key", how="left")
    obligatorias = ["temp_media_c", "dias_calor_extremo_por_estacion_anio", "precio_suelo_eur_m2", "ftth_por_1000_hab",
                    "embalses_pct_llenado", "demanda_2025_mwh", "volumen_hm3", "pct_estudios_superiores_prov_2024"]
    a = a.dropna(subset=obligatorias).reset_index(drop=True)
    t = pd.read_parquet(OUT / "parquet" / "tendencias_provincia.parquet")
    ok = t["fiabilidad"].isin(["significativa", "orientativa (pocos puntos)"])
    t["pend"] = t["pendiente_rel_pct_anual"].where(ok)               # tendencia no fiable -> vacío -> neutra
    piv = t.pivot(index="provincia_key", columns="variable", values="pend").add_prefix("tend_").reset_index()
    return a.merge(piv, on="provincia_key", how="left")


def criterios_cpd(base: pd.DataFrame, entrada: dict) -> pd.DataFrame:
    """Añade las variables que dependen del CPD pedido: consumo (con PUE ajustado al clima de cada provincia),
    cuota sobre la demanda provincial y presión del agua del CPD sobre los embalses."""
    d = base.copy()
    wue = entrada.get("wue") or f.wue_por_defecto(entrada["refrigeracion"])
    pue = d["temp_media_c"].apply(lambda t: f.pue_efectivo(entrada["pue"], t))
    d["consumo_mwh"] = [f.consumo_anual_mwh(entrada["potencia_ti_mw"], p) for p in pue]
    d["cuota_pct"] = 100 * d["consumo_mwh"] / d["demanda_2025_mwh"]
    d["presion_pct"] = 100 * f.agua_anual_m3(entrada["potencia_ti_mw"], wue) / (d["volumen_hm3"] * 1e6)
    return d


# ------------------------------------------------------------------------------------------- puntuación
def puntuar(x: pd.Series, mayor_mejor: bool) -> pd.Series:
    """Normaliza a 0-1 (1 = mejor para el CPD): recorta extremos (winsor) y reescala mínimo-máximo; invierte si 'menor es mejor'."""
    if x.isna().all():
        return pd.Series(np.nan, index=x.index)                       # sin datos fiables: el llamador lo trata como neutro
    w = cargar_config()["ranking"]["winsor_pct"]
    lo, hi = np.nanpercentile(x, w), np.nanpercentile(x, 100 - w)
    z = ((x.clip(lo, hi) - lo) / (hi - lo)) if hi > lo else pd.Series(0.5, index=x.index)
    return z if mayor_mejor else 1 - z


def notas_criterios(d: pd.DataFrame, peso_tendencia: float | None = None) -> pd.DataFrame:
    """Nota 0-1 de cada criterio = media de sus variables de nivel; si hay tendencia: 80 % nivel + 20 % tendencia
    (la tendencia no fiable vale 0,5, neutra)."""
    wt = cargar_config()["ranking"]["peso_tendencia"] if peso_tendencia is None else peso_tendencia
    n = pd.DataFrame(index=d.index)
    for crit in CRITERIOS:
        nivel = pd.concat([puntuar(d[c], mm) for c, mm in NIVEL[crit]], axis=1).mean(axis=1)
        if crit in TENDENCIA:
            tend = pd.concat([puntuar(d[f"tend_{v}"], mm).fillna(0.5) for v, mm in TENDENCIA[crit]], axis=1).mean(axis=1)
            n[crit] = (1 - wt) * nivel + wt * tend
        else:
            n[crit] = nivel
    return n


def ajustar_pesos(entrada: dict) -> dict:
    """Pesos por defecto ajustados al CPD pedido (p. ej. refrigeración evaporativa -> más peso al agua) y renormalizados a 100."""
    cfg = cargar_config()["ranking"]
    w = dict(cfg["pesos"]); aj = cfg["ajustes"]
    w["agua"] *= aj.get(f"agua_{entrada['refrigeracion']}", 1.0)
    if entrada["pue"] < aj["clima_si_pue_menor_de"]:
        w["clima"] *= aj["clima_multiplicador"]
    if entrada["potencia_ti_mw"] > aj["energia_si_potencia_mayor_de_mw"]:
        w["energia"] *= aj["energia_multiplicador"]
    if entrada.get("trafico_pico_gbps", 0) > aj["conectividad_si_trafico_pico_gbps_mayor_de"]:
        w["conectividad"] *= aj["conectividad_multiplicador"]
    tot = sum(w.values())
    return {k: 100 * v / tot for k, v in w.items()}


def topsis(notas: pd.DataFrame, pesos: dict) -> pd.Series:
    """TOPSIS: nota = d(anti-ideal) / (d(ideal) + d(anti-ideal)), con distancias euclídeas ponderadas. Entre 0 y 1."""
    w = np.array([pesos[c] for c in notas.columns]) / sum(pesos.values())
    v = notas.to_numpy() * w
    mejor, peor = v.max(axis=0), v.min(axis=0)
    dp, dm = np.sqrt(((v - mejor) ** 2).sum(axis=1)), np.sqrt(((v - peor) ** 2).sum(axis=1))
    return pd.Series(dm / (dp + dm), index=notas.index)


def suma_ponderada(notas: pd.DataFrame, pesos: dict) -> pd.Series:
    """Método alternativo y más simple (suma de nota x peso), solo para comparar con TOPSIS."""
    return sum(notas[c] * pesos[c] for c in notas.columns) / sum(pesos.values())


def ranking(entrada: dict, pesos: dict | None = None, base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ranking completo para un CPD: devuelve una fila por provincia con nota TOPSIS (0-100), posición, notas por criterio,
    puntos fuertes y débiles (para que el chatbot lo explique)."""
    d = criterios_cpd(datos_base() if base is None else base, entrada)
    pesos = ajustar_pesos(entrada) if pesos is None else pesos
    n = notas_criterios(d)
    r = d[["provincia_key", "provincia", "n_cpds_existentes", "cuota_pct", "presion_pct"]].copy()
    r["nota_topsis"] = 100 * topsis(n, pesos)
    r["nota_suma_ponderada"] = 100 * suma_ponderada(n, pesos)
    for c in CRITERIOS:
        r[f"nota_{c}"] = n[c]
    r["puntos_fuertes"] = [", ".join(n.loc[i].sort_values(ascending=False).index[:2]) for i in r.index]
    r["puntos_debiles"] = [", ".join(n.loc[i].sort_values().index[:2]) for i in r.index]
    r["posicion"] = r["nota_topsis"].rank(ascending=False, method="min").astype(int)
    return r.sort_values("posicion").reset_index(drop=True)


# ---------------------------------------------------------------------------- sensibilidad y validación
def sensibilidad(entrada: dict) -> tuple[pd.DataFrame, dict]:
    """(1) Se quita o se duplica cada criterio y se mide cuánto cambia el ranking. (2) 1.000 combinaciones aleatorias de pesos
    alrededor de los de partida: correlación media con el ranking base y estabilidad del top 10."""
    cfg = cargar_config()["ranking"]
    d = criterios_cpd(datos_base(), entrada)
    n = notas_criterios(d)
    w0 = ajustar_pesos(entrada)
    base = topsis(n, w0)
    top0 = set(base.nlargest(10).index)
    filas = []
    for c in CRITERIOS:
        for etiqueta, mult in (("quitar", 0.0), ("x2", 2.0), ("x0,5", 0.5)):
            w = dict(w0); w[c] *= mult
            s = topsis(n, w)
            filas.append({"criterio": c, "cambio": etiqueta, "spearman_con_base": spearmanr(base, s)[0],
                          "top10_que_se_mantiene": len(top0 & set(s.nlargest(10).index))})
    for etiqueta, wt in (("sin tendencia (0 %)", 0.0), ("tendencia x2 (40 %)", 0.4)):
        s = topsis(notas_criterios(d, wt), w0)
        filas.append({"criterio": "peso de la tendencia", "cambio": etiqueta, "spearman_con_base": spearmanr(base, s)[0],
                      "top10_que_se_mantiene": len(top0 & set(s.nlargest(10).index))})
    rng = np.random.default_rng(42)
    alfa = np.array([w0[c] for c in CRITERIOS]) / 100 * cfg["concentracion_dirichlet"]
    rho, dentro = [], pd.Series(0.0, index=d.index)
    for _ in range(cfg["n_sensibilidad"]):
        w = dict(zip(CRITERIOS, rng.dirichlet(alfa) * 100))
        s = topsis(n, w)
        rho.append(spearmanr(base, s)[0])
        dentro[s.nlargest(10).index] += 1
    dentro /= cfg["n_sensibilidad"]
    resumen = {"spearman_medio": float(np.mean(rho)), "spearman_p5": float(np.percentile(rho, 5)),
               "estabilidad_top10_base": float(dentro[list(top0)].mean()),
               "top10": [d.loc[i, "provincia"] for i in base.nlargest(10).index],
               "frecuencia_top10": {d.loc[i, "provincia"]: float(dentro[i]) for i in base.nlargest(10).index}}
    return pd.DataFrame(filas), resumen


def auc(score: pd.Series, positivo: pd.Series) -> float:
    """AUC = probabilidad de que una provincia con CPD tenga más nota que una sin CPD (0,5 = azar)."""
    p, q = score[positivo], score[~positivo]
    return float(mannwhitneyu(p, q).statistic / (len(p) * len(q)))


def diagnostico(r: pd.DataFrame, entrada: dict) -> pd.DataFrame:
    """¿Se parece el ranking a dónde ya hay CPDs? AUC de la nota final, de TOPSIS vs suma ponderada y de cada criterio por separado."""
    tiene = r["n_cpds_existentes"] > 0
    filas = [{"medida": "Nota final TOPSIS", "auc_vs_cpds": auc(r["nota_topsis"], tiene)},
             {"medida": "Nota suma ponderada", "auc_vs_cpds": auc(r["nota_suma_ponderada"], tiene)}]
    filas += [{"medida": f"Solo criterio: {c}", "auc_vs_cpds": auc(r[f"nota_{c}"], tiene)} for c in CRITERIOS]
    sp = spearmanr(r["nota_topsis"], r["nota_suma_ponderada"])[0]
    filas.append({"medida": "Spearman TOPSIS vs suma ponderada", "auc_vs_cpds": sp})
    return pd.DataFrame(filas)


# Etiquetas en inglés para MOSTRAR (los ficheros y el código siguen usando los nombres originales de `diagnostico()["medida"]` y de los criterios)
ETIQUETA_CRITERIO = {"energia": "Electricity", "clima": "Climate", "conectividad": "Internet connection", "agua": "Water",
                     "suelo": "Land", "talento": "Skilled workforce"}


def medida_en(medida: str) -> str:
    """Nombre en inglés de una `medida` de `diagnostico()`: 'Nota final TOPSIS' -> 'Final TOPSIS score'; 'Solo criterio: suelo' -> 'Criterion only: Land'."""
    fijas = {"Nota final TOPSIS": "Final TOPSIS score", "Nota suma ponderada": "Weighted-sum score",
             "Spearman TOPSIS vs suma ponderada": "Spearman TOPSIS vs weighted sum"}
    if medida in fijas:
        return fijas[medida]
    if medida.startswith("Solo criterio: "):
        c = medida.split(": ", 1)[1]
        return "Criterion only: " + ETIQUETA_CRITERIO.get(c, c)
    return medida


def guardar(nombre: str, df: pd.DataFrame) -> None:
    for fmt in ("parquet", "csv"):
        (OUT / fmt).mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "parquet" / f"{nombre}.parquet", index=False)
    df.to_csv(OUT / "csv" / f"{nombre}.csv", index=False, encoding="utf-8-sig")


PERFILES = {   # CPDs de ejemplo para ver cómo cambia el ranking al ajustar los pesos
    "A. 20 MW, evaporative (example)": ENTRADA_EJEMPLO,
    "B. 20 MW, air": {**ENTRADA_EJEMPLO, "refrigeracion": "aire"},
    "C. 80 MW, air, PUE 1.25": {**ENTRADA_EJEMPLO, "potencia_ti_mw": 80.0, "refrigeracion": "aire", "pue": 1.25},
}


def main() -> None:
    r = ranking(ENTRADA_EJEMPLO)
    guardar("ranking_provincias", r)
    print(f"Weights used: { {k: round(v, 1) for k, v in ajustar_pesos(ENTRADA_EJEMPLO).items()} }")
    print(r[["posicion", "provincia", "nota_topsis", "puntos_fuertes", "puntos_debiles", "n_cpds_existentes"]].head(10).round(1).to_string(index=False))
    print("...\n", r[["posicion", "provincia", "nota_topsis"]].tail(3).round(1).to_string(index=False))
    s, res = sensibilidad(ENTRADA_EJEMPLO)
    guardar("ranking_sensibilidad_criterios", s)
    print("Sensitivity (1,000 random weights):", {k: v for k, v in res.items() if k not in ("top10", "frecuencia_top10")})
    print("Frequency in the top 10:", {k: round(v, 2) for k, v in res["frecuencia_top10"].items()})
    pd.DataFrame([{"medida": k, "valor": v} for k, v in res.items() if k not in ("top10", "frecuencia_top10")]).pipe(
        lambda x: guardar("ranking_sensibilidad_resumen", x))
    guardar("ranking_sensibilidad_top10", pd.DataFrame({"provincia": list(res["frecuencia_top10"]),
                                                        "frecuencia_en_top10": list(res["frecuencia_top10"].values())}))
    dg = diagnostico(r, ENTRADA_EJEMPLO)
    guardar("ranking_diagnostico", dg)
    print(dg.round(3).to_string(index=False))
    esc = []
    for nombre, e in PERFILES.items():
        rr = ranking(e)
        w = ajustar_pesos(e)
        top = rr.head(5)
        esc.append({"perfil": nombre, "pesos": ", ".join(f"{k} {v:.0f}" for k, v in w.items()),
                    "top5": ", ".join(top["provincia"]), "auc_vs_cpds": auc(rr["nota_topsis"], rr["n_cpds_existentes"] > 0)})
    guardar("ranking_escenarios_ejemplo", pd.DataFrame(esc))
    print(pd.DataFrame(esc).to_string(index=False))


if __name__ == "__main__":
    main()
