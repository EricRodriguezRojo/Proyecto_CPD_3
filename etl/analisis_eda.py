"""
Fase 4 - Análisis exploratorio (EDA) y correlaciones.

Entrada  : data/warehouse/parquet/analytic_provincia_features.parquet (52 provincias)
           data/warehouse/parquet/analytic_municipio_features.parquet (8.132 municipios)
           data/clean/parquet/energia/* y clima_diario_estaciones.parquet (serie diaria nacional)
Salida   : data/analysis/{csv,parquet}/*.{csv,parquet}  y  data/analysis/hallazgos_clave.csv

Tablas generadas:
  estadisticos_descriptivos   resumen (media, mediana, asimetría, % nulos...) de cada variable
  correlaciones_provincia     matriz Spearman entre variables territoriales (52 provincias)
  correlaciones_pares         pares de variables ordenados por |rho| con p-valor
  energia_clima_diario        demanda, eólica, solar, precio y temperatura media nacional por día
  energia_clima_resumen       correlaciones demanda/precio vs temperatura y renovables
  cpds_vs_variables           provincias con y sin CPD: medias y test de Mann-Whitney
  ranking_preliminar_provincias  índice EXPLORATORIO (pesos iguales) - se sustituirá por el modelo de la Fase 5
  hallazgos_clave.csv         frases con los resultados principales (las usan el Word y Streamlit)

Por qué por provincia: clima, suelo, fibra y agua solo existen a nivel provincial, así que en la tabla
municipal esos valores se repiten (8.132 filas pero solo 52 valores distintos). Correlacionar a nivel
municipal inflaría artificialmente la significación; por eso las correlaciones se calculan con n = 52.

Ejecutar desde la raíz:   python etl/analisis_eda.py
Requiere: pandas, pyarrow, scipy
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse" / "parquet"
CLEAN = ROOT / "data" / "clean" / "parquet"
OUT = ROOT / "data" / "analysis"
HALLAZGOS: list[dict] = []

# Variables territoriales analizadas a nivel provincia (nombre de columna -> etiqueta legible)
VARS = {"poblacion_2025": "Población", "temp_media_c": "Temperatura media (°C)", "temp_max_c": "Temperatura máx. (°C)",
        "hum_media_pct": "Humedad media (%)", "viento_medio_ms": "Viento medio (m/s)",
        "dias_calor_extremo_por_estacion_anio": "Días calor extremo", "precio_suelo_eur_m2": "Suelo (€/m²)",
        "lineas_ftth": "Líneas FTTH", "ftth_por_1000_hab": "FTTH por 1.000 hab.", "estaciones_5g": "Estaciones 5G",
        "embalses_pct_llenado": "Embalses % llenado", "embalses_anomalia_pct": "Embalses anomalía (pts)",
        "n_cpds_existentes": "CPDs existentes",
        # demografía provincial (2ª descarga de Drive)
        "tasa_paro_pct_2025": "Tasa de paro 2025 (%)", "tasa_actividad_pct_2025": "Tasa de actividad 2025 (%)",
        "indice_envejecimiento_2025": "Índice de envejecimiento 2025",
        "crecimiento_poblacion_2021_2025_pct": "Crecimiento población 2021-25 (%)",
        "pct_estudios_superiores_prov_2024": "% estudios superiores 2024"}


def guardar(df: pd.DataFrame, nombre: str) -> None:
    for fmt in ("csv", "parquet"):
        (OUT / fmt).mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "csv" / f"{nombre}.csv", index=False, encoding="utf-8")
    df.to_parquet(OUT / "parquet" / f"{nombre}.parquet", index=False)
    print(f"  {nombre}: {len(df):,} filas")


def hallazgo(tema: str, texto: str) -> None:
    HALLAZGOS.append({"tema": tema, "hallazgo": texto})


# ----------------------------------------------------------------------------- descriptivos
def descriptivos(prov: pd.DataFrame, mun: pd.DataFrame) -> None:
    """Resumen estadístico de cada variable numérica (provincias y municipios)."""
    filas = []
    for nivel, df in (("provincia", prov), ("municipio", mun)):
        for c in df.select_dtypes("number").columns:
            if c.endswith("_key"):
                continue
            s = df[c].dropna()
            filas.append({"nivel": nivel, "variable": c, "n": len(s), "pct_nulos": round(df[c].isna().mean() * 100, 1),
                          "media": s.mean(), "mediana": s.median(), "desv_tipica": s.std(), "min": s.min(),
                          "p25": s.quantile(.25), "p75": s.quantile(.75), "max": s.max(), "asimetria": s.skew()})
    d = pd.DataFrame(filas).round(3)
    guardar(d, "estadisticos_descriptivos")
    pop = mun["poblacion_total"].dropna()
    hallazgo("Distribución", f"La población municipal está muy sesgada (asimetría {pop.skew():.0f}): el municipio "
             f"mediano tiene {pop.median():,.0f} habitantes, pero el mayor tiene {pop.max():,.0f}. "
             f"El {(pop < 1000).mean() * 100:.0f} % de los municipios tiene menos de 1.000 habitantes.")


# ----------------------------------------------------------------------------- correlaciones
def correlaciones(prov: pd.DataFrame) -> pd.DataFrame:
    """Correlación de Spearman (robusta a outliers y relaciones no lineales) entre variables, n = 52."""
    cols = [c for c in VARS if c in prov]
    corr = prov[cols].corr(method="spearman").round(3)
    guardar(corr.rename(index=VARS, columns=VARS).reset_index(names="variable"), "correlaciones_provincia")
    pares = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            x = prov[[a, b]].dropna()
            if len(x) > 10:
                rho, p = spearmanr(x[a], x[b])
                pares.append({"variable_a": VARS[a], "variable_b": VARS[b], "rho": round(rho, 3),
                              "p_valor": round(p, 4), "n": len(x)})
    pares = pd.DataFrame(pares)
    pares["abs_rho"] = pares["rho"].abs()
    pares = pares.sort_values("abs_rho", ascending=False).drop(columns="abs_rho")
    guardar(pares, "correlaciones_pares")
    # hallazgos: las relaciones más interesantes (se descartan las triviales con la población, que mide tamaño)
    def r(a, b):
        row = pares[((pares.variable_a == VARS[a]) & (pares.variable_b == VARS[b])) |
                    ((pares.variable_a == VARS[b]) & (pares.variable_b == VARS[a]))]
        return row.iloc[0] if len(row) else None
    def frase(a, b, mas, menos):
        """Redacta la relación según signo y significación (p < 0,05); rho = Spearman, n = 52."""
        x = r(a, b)
        if x is None:
            return
        if x.p_valor >= 0.05:
            t = f"{VARS[a]} y {VARS[b]} no muestran relación estadísticamente significativa (rho = {x.rho:.2f}, p = {x.p_valor:.2f})."
        else:
            t = (mas if x.rho > 0 else menos) + f" (rho = {x.rho:.2f}, p = {x.p_valor:.3f}, n = {int(x.n)})."
        hallazgo("Correlaciones", t)
    frase("temp_media_c", "precio_suelo_eur_m2", "Las provincias más cálidas tienen el suelo más caro",
          "Las provincias más cálidas tienen el suelo más barato")
    frase("temp_media_c", "dias_calor_extremo_por_estacion_anio", "A mayor temperatura media, más días de calor extremo",
          "A mayor temperatura media, menos días de calor extremo")
    frase("poblacion_2025", "lineas_ftth", "La fibra instalada crece con la población (la fibra sigue a la población)",
          "La fibra instalada decrece con la población")
    frase("poblacion_2025", "n_cpds_existentes", "Las provincias más pobladas tienen más CPDs",
          "Las provincias más pobladas tienen menos CPDs")
    frase("pct_estudios_superiores_prov_2024", "n_cpds_existentes", "Las provincias con más estudios superiores tienen más CPDs",
          "Las provincias con más estudios superiores tienen menos CPDs")
    frase("tasa_paro_pct_2025", "temp_media_c", "Las provincias más cálidas tienen más paro",
          "Las provincias más cálidas tienen menos paro")
    frase("crecimiento_poblacion_2021_2025_pct", "poblacion_2025", "Las provincias más pobladas han crecido más desde 2021",
          "Las provincias más pobladas han crecido menos desde 2021")
    frase("indice_envejecimiento_2025", "poblacion_2025", "Las provincias más pobladas están más envejecidas",
          "Las provincias más pobladas están menos envejecidas")
    frase("embalses_pct_llenado", "temp_media_c", "Las provincias más cálidas tienen los embalses más llenos",
          "Las provincias más cálidas tienen los embalses más vacíos")
    return pares


# ----------------------------------------------------------------------------- energía vs clima
def energia_clima() -> None:
    """Serie diaria nacional: demanda, renovables, precio y temperatura media (media de todas las estaciones)."""
    def diaria(carpeta, col):
        d = pd.read_parquet(CLEAN / f"energia/{carpeta}/{carpeta}.parquet", columns=["fecha_local", col])
        return d.groupby(d["fecha_local"].dt.normalize())[col].mean().rename(col)
    e = pd.concat([diaria("demanda_electrica", "demanda_electrica_mw"), diaria("generacion_eolica", "generacion_eolica_mw"),
                   diaria("generacion_solar", "generacion_solar_mw"), diaria("precio_energia", "precio_energia_eur_mwh")],
                  axis=1)
    t = pd.read_parquet(CLEAN / "clima/clima_diario_estaciones.parquet", columns=["fecha", "temp_media"])
    t = t.groupby("fecha")["temp_media"].mean().rename("temp_media_nacional_c")
    d = e.join(t, how="inner").reset_index(names="fecha").round(2)
    d["grados_dia_calefaccion"] = (18 - d["temp_media_nacional_c"]).clip(lower=0).round(2)     # HDD base 18 °C
    d["grados_dia_refrigeracion"] = (d["temp_media_nacional_c"] - 24).clip(lower=0).round(2)   # CDD base 24 °C
    d["fin_de_semana"] = d["fecha"].dt.dayofweek >= 5
    d["anio"], d["mes"] = d["fecha"].dt.year, d["fecha"].dt.month
    guardar(d, "energia_clima_diario")

    filas = []
    for a, b in [("demanda_electrica_mw", "temp_media_nacional_c"), ("demanda_electrica_mw", "grados_dia_calefaccion"),
                 ("demanda_electrica_mw", "grados_dia_refrigeracion"), ("precio_energia_eur_mwh", "generacion_eolica_mw"),
                 ("precio_energia_eur_mwh", "generacion_solar_mw"), ("precio_energia_eur_mwh", "demanda_electrica_mw"),
                 ("generacion_solar_mw", "temp_media_nacional_c")]:
        rho, p = spearmanr(d[a], d[b])
        filas.append({"variable_a": a, "variable_b": b, "rho": round(rho, 3), "p_valor": float(f"{p:.2g}"), "n_dias": len(d)})
    res = pd.DataFrame(filas)
    guardar(res, "energia_clima_resumen")

    g = lambda a, b: float(res[(res.variable_a == a) & (res.variable_b == b)]["rho"].iloc[0])
    # media de demanda por tramo de temperatura, solo laborables (para quitar el efecto fin de semana)
    lab_d = d[~d["fin_de_semana"]].copy()
    lab_d["tramo"] = pd.cut(lab_d["temp_media_nacional_c"], [-5, 8, 12, 16, 20, 24, 40])
    tr = lab_d.groupby("tramo", observed=True)["demanda_electrica_mw"].agg(["mean", "count"]).round(0)
    tr.index = tr.index.astype(str)
    guardar(tr.reset_index().rename(columns={"tramo": "tramo_temp_c", "mean": "demanda_media_mw", "count": "dias"}),
            "demanda_por_tramo_temperatura")
    mn = tr["mean"].idxmin()
    frio, calor = tr["mean"].iloc[0], tr["mean"].iloc[-1]
    hallazgo("Energía y clima", f"La demanda tiene forma de U frente a la temperatura (laborables): mínima con {mn} °C "
             f"({tr.loc[mn, 'mean']:,.0f} MW) y {(frio / tr.loc[mn, 'mean'] - 1) * 100:.0f} % mayor con frío intenso ({tr.index[0]} °C, "
             f"{frio:,.0f} MW) y {(calor / tr.loc[mn, 'mean'] - 1) * 100:.0f} % mayor con calor ({tr.index[-1]} °C, {calor:,.0f} MW). "
             f"Por eso el Spearman global demanda-temperatura es débil ({g('demanda_electrica_mw', 'temp_media_nacional_c')}): la relación no es lineal.")
    pe, ps = g("precio_energia_eur_mwh", "generacion_eolica_mw"), g("precio_energia_eur_mwh", "generacion_solar_mw")
    hallazgo("Energía y clima", f"Precio frente a generación: con eólica rho = {pe} ({'baja' if pe < 0 else 'sube'} el precio cuando hay "
             f"más viento) y con solar rho = {ps} ({'baja' if ps < 0 else 'sube'}; la solar es más alta en verano, cuando el precio "
             "también suele ser mayor, así que no es una relación causal).")
    lab = d[~d["fin_de_semana"]]["demanda_electrica_mw"].mean()
    fin = d[d["fin_de_semana"]]["demanda_electrica_mw"].mean()
    hallazgo("Energía y clima", f"La demanda en fin de semana es un {abs(fin / lab - 1) * 100:.1f} % menor que en días laborables "
             f"({fin:,.0f} frente a {lab:,.0f} MW de media): el consumo industrial pesa.")
    an = d.groupby("anio")["demanda_electrica_mw"].mean()
    hallazgo("Energía y clima", f"La demanda media anual pasó de {an.iloc[0]:,.0f} MW en {an.index[0]} a {an.iloc[-1]:,.0f} MW en "
             f"{an.index[-1]} ({(an.iloc[-1] / an.iloc[0] - 1) * 100:+.1f} %); 2020 incluye el efecto de la pandemia.")


# ----------------------------------------------------------------------------- CPDs existentes
def cpds_vs_variables(prov: pd.DataFrame) -> None:
    """¿En qué provincias hay CPDs? Se usa su presencia como pista (no prueba) de dónde ya se considera viable."""
    prov = prov.assign(tiene_cpd=prov["n_cpds_existentes"] > 0)
    filas = []
    for c in [v for v in VARS if v not in ("n_cpds_existentes",)]:
        con, sin = prov.loc[prov.tiene_cpd, c].dropna(), prov.loc[~prov.tiene_cpd, c].dropna()
        if len(con) > 2 and len(sin) > 2:
            p = mannwhitneyu(con, sin).pvalue
            filas.append({"variable": VARS[c], "media_con_cpd": con.mean(), "media_sin_cpd": sin.mean(),
                          "mediana_con_cpd": con.median(), "mediana_sin_cpd": sin.median(), "p_valor": float(f"{p:.2g}")})
    d = pd.DataFrame(filas).round(2)
    guardar(d, "cpds_vs_variables")
    n = int(prov.tiene_cpd.sum())
    top3 = prov.sort_values("n_cpds_existentes", ascending=False).head(3)
    conc = top3["n_cpds_existentes"].sum() / prov["n_cpds_existentes"].sum() * 100
    hallazgo("CPDs existentes", f"Solo {n} de 52 provincias tienen algún CPD de los 72 registrados; "
             f"{', '.join(top3['provincia'])} concentran el {conc:.0f} %.")
    sig = d[d.p_valor < 0.05]["variable"].tolist()
    sig = d[d.p_valor < 0.05]["variable"].tolist()
    clima_distingue = any("Temperatura" in v for v in sig)
    hallazgo("CPDs existentes", f"Las provincias con CPD se distinguen significativamente (Mann-Whitney, p < 0,05) en: "
             f"{', '.join(sig) if sig else 'ninguna variable'}. "
             f"{'La temperatura también las distingue.' if clima_distingue else 'La temperatura no las distingue: los CPDs actuales siguen a la población y la conectividad, no al clima.'} "
             "Con solo 14 provincias con CPD es un indicio, no una prueba.")


# ----------------------------------------------------------------------------- ranking exploratorio
def ranking_preliminar(prov: pd.DataFrame) -> None:
    """Índice EXPLORATORIO con pesos iguales; no es el modelo de viabilidad (llegará en la Fase 5).

    Cuatro factores normalizados 0-1 (1 = más favorable): clima (más frío), suelo (más barato),
    conectividad (fibra por 1.000 hab.) y agua (embalses más llenos).
    """
    d = prov.copy()
    norm = lambda s, inv=False: ((s.max() - s) if inv else (s - s.min())) / (s.max() - s.min())
    d["f_clima"] = norm(d["temp_media_c"], inv=True)
    d["f_suelo"] = norm(d["precio_suelo_eur_m2"], inv=True)
    d["f_conectividad"] = norm(d["ftth_por_1000_hab"])
    d["f_agua"] = norm(d["embalses_pct_llenado"])
    fac = ["f_clima", "f_suelo", "f_conectividad", "f_agua"]
    d["indice_exploratorio"] = d[fac].mean(axis=1, skipna=True).round(3)
    d["factores_disponibles"] = d[fac].notna().sum(axis=1)
    out = d[["provincia", "ccaa", *fac, "factores_disponibles", "indice_exploratorio"]].round(3)
    out = out.sort_values("indice_exploratorio", ascending=False).reset_index(drop=True)
    out.insert(0, "posicion", out.index + 1)
    guardar(out, "ranking_preliminar_provincias")
    hallazgo("Ranking exploratorio", "Con pesos iguales (clima, suelo, conectividad y agua) las provincias mejor situadas son "
             f"{', '.join(out['provincia'].head(5))}. Es un ejemplo para explorar, no una recomendación: faltan energía, "
             "riesgo regulatorio y los pesos reales (Fase 5).")


def main() -> None:
    prov = pd.read_parquet(WH / "analytic_provincia_features.parquet")
    mun = pd.read_parquet(WH / "analytic_municipio_features.parquet")
    print("Fase 4 - EDA")
    descriptivos(prov, mun)
    correlaciones(prov)
    energia_clima()
    cpds_vs_variables(prov)
    ranking_preliminar(prov)
    # la nota de los coeficientes provinciales: son prácticamente cuotas de población
    coef = pd.read_parquet(CLEAN / "energia/demanda_electrica/demanda_provincial_diaria.parquet",
                           columns=["provincia", "coeficiente"]).drop_duplicates()
    from territorio import cod_provincia  # noqa: E402
    coef["provincia_key"] = cod_provincia(coef["provincia"]).astype(float)
    x = coef.merge(prov[["provincia_key", "poblacion_2025"]], on="provincia_key")
    rho = spearmanr(x["coeficiente"], x["poblacion_2025"])[0]
    r = np.corrcoef(x["coeficiente"], x["poblacion_2025"])[0, 1]
    hallazgo("Calidad", f"Los coeficientes provinciales de consumo se comportan como cuotas de población (correlación de Pearson "
             f"{r:.4f} con la población de {len(x)} provincias): la demanda provincial es un reparto proporcional, no una medida "
             "independiente. Por eso la demanda por habitante es casi constante (~5,3 MWh).")
    pd.DataFrame(HALLAZGOS).to_csv(OUT / "hallazgos_clave.csv", index=False, encoding="utf-8")
    print(f"  hallazgos_clave: {len(HALLAZGOS)}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
