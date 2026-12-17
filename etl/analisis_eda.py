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


# Nombre en inglés de cada variable, SOLO para redactar los hallazgos (las tablas conservan los nombres originales en español)
VARS_EN = {"Población": "Population", "Temperatura media (°C)": "Mean temperature (°C)", "Temperatura máx. (°C)": "Max. temperature (°C)",
           "Humedad media (%)": "Mean humidity (%)", "Viento medio (m/s)": "Mean wind (m/s)", "Días calor extremo": "Extreme-heat days",
           "Suelo (€/m²)": "Land (€/m²)", "Líneas FTTH": "FTTH lines", "FTTH por 1.000 hab.": "FTTH per 1,000 inhabitants",
           "Estaciones 5G": "5G stations", "Embalses % llenado": "Reservoir fill (%)", "Embalses anomalía (pts)": "Reservoir anomaly (pts)",
           "CPDs existentes": "Existing data centers", "Tasa de paro 2025 (%)": "Unemployment rate 2025 (%)",
           "Tasa de actividad 2025 (%)": "Activity rate 2025 (%)", "Índice de envejecimiento 2025": "Aging index 2025",
           "Crecimiento población 2021-25 (%)": "Population growth 2021-25 (%)", "% estudios superiores 2024": "% higher education 2024"}


def guardar(df: pd.DataFrame, nombre: str) -> None:
    for fmt in ("csv", "parquet"):
        (OUT / fmt).mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "csv" / f"{nombre}.csv", index=False, encoding="utf-8")
    df.to_parquet(OUT / "parquet" / f"{nombre}.parquet", index=False)
    print(f"  {nombre}: {len(df):,} filas")


def hallazgo(tema: str, texto: str) -> None:
    HALLAZGOS.append({"tema": tema, "hallazgo": texto, "hallazgo_es": ""})


def traduccion(texto_es: str) -> None:
    """Añade la versión en español del ÚLTIMO hallazgo registrado (la web la muestra cuando el usuario elige español)."""
    HALLAZGOS[-1]["hallazgo_es"] = texto_es


def n_es(x: float, dec: int = 0) -> str:
    """Número con el formato español: 3506730 -> '3.506.730'; 0.64 (dec=2) -> '0,64'."""
    return f"{x:,.{dec}f}".translate(str.maketrans(",.", ".,"))


# Las frases de las correlaciones, en español (clave: el texto en inglés de `frase`)
FRASES_ES = {
    "The warmer provinces have more expensive land": "Las provincias más cálidas tienen el suelo más caro",
    "The warmer provinces have cheaper land": "Las provincias más cálidas tienen el suelo más barato",
    "The higher the mean temperature, the more extreme-heat days": "Cuanto mayor es la temperatura media, más días de calor extremo",
    "The higher the mean temperature, the fewer extreme-heat days": "Cuanto mayor es la temperatura media, menos días de calor extremo",
    "Installed fiber grows with population (fiber follows population)": "La fibra instalada crece con la población (la fibra sigue a la población)",
    "Installed fiber decreases with population": "La fibra instalada disminuye con la población",
    "The more populated provinces have more data centers": "Las provincias más pobladas tienen más centros de datos",
    "The more populated provinces have fewer data centers": "Las provincias más pobladas tienen menos centros de datos",
    "Provinces with more higher education have more data centers": "Las provincias con más estudios superiores tienen más centros de datos",
    "Provinces with more higher education have fewer data centers": "Las provincias con más estudios superiores tienen menos centros de datos",
    "The warmer provinces have higher unemployment": "Las provincias más cálidas tienen más paro",
    "The warmer provinces have lower unemployment": "Las provincias más cálidas tienen menos paro",
    "The more populated provinces have grown more since 2021": "Las provincias más pobladas han crecido más desde 2021",
    "The more populated provinces have grown less since 2021": "Las provincias más pobladas han crecido menos desde 2021",
    "The more populated provinces are more aged": "Las provincias más pobladas están más envejecidas",
    "The more populated provinces are less aged": "Las provincias más pobladas están menos envejecidas",
    "The warmer provinces have fuller reservoirs": "Las provincias más cálidas tienen los embalses más llenos",
    "The warmer provinces have emptier reservoirs": "Las provincias más cálidas tienen los embalses más vacíos"}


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
    hallazgo("Distribution", f"Municipal population is highly skewed (skewness {pop.skew():.0f}): the median municipality "
             f"has {pop.median():,.0f} inhabitants, but the largest has {pop.max():,.0f}. "
             f"{(pop < 1000).mean() * 100:.0f}% of municipalities have fewer than 1,000 inhabitants.")
    traduccion(f"La población municipal está muy sesgada (asimetría {pop.skew():.0f}): el municipio mediano tiene {n_es(pop.median())} habitantes, "
               f"pero el mayor tiene {n_es(pop.max())}. El {n_es((pop < 1000).mean() * 100)} % de los municipios tiene menos de 1.000 habitantes.")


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
        """Redacta la relación (en inglés) según signo y significación (p < 0,05); rho = Spearman, n = 52."""
        x = r(a, b)
        if x is None:
            return
        if x.p_valor >= 0.05:
            t = f"{VARS_EN[VARS[a]]} and {VARS_EN[VARS[b]]} show no statistically significant relationship (rho = {x.rho:.2f}, p = {x.p_valor:.2f})."
        else:
            t = (mas if x.rho > 0 else menos) + f" (rho = {x.rho:.2f}, p = {x.p_valor:.3f}, n = {int(x.n)})."
        hallazgo("Correlations", t)
        if x.p_valor >= 0.05:
            traduccion(f"{VARS[a]} y {VARS[b]} no muestran una relación estadísticamente significativa (rho = {n_es(x.rho, 2)}, p = {n_es(x.p_valor, 2)}).")
        else:
            traduccion(FRASES_ES[mas if x.rho > 0 else menos] + f" (rho = {n_es(x.rho, 2)}, p = {n_es(x.p_valor, 3)}, n = {int(x.n)}).")
    frase("temp_media_c", "precio_suelo_eur_m2", "The warmer provinces have more expensive land",
          "The warmer provinces have cheaper land")
    frase("temp_media_c", "dias_calor_extremo_por_estacion_anio", "The higher the mean temperature, the more extreme-heat days",
          "The higher the mean temperature, the fewer extreme-heat days")
    frase("poblacion_2025", "lineas_ftth", "Installed fiber grows with population (fiber follows population)",
          "Installed fiber decreases with population")
    frase("poblacion_2025", "n_cpds_existentes", "The more populated provinces have more data centers",
          "The more populated provinces have fewer data centers")
    frase("pct_estudios_superiores_prov_2024", "n_cpds_existentes", "Provinces with more higher education have more data centers",
          "Provinces with more higher education have fewer data centers")
    frase("tasa_paro_pct_2025", "temp_media_c", "The warmer provinces have higher unemployment",
          "The warmer provinces have lower unemployment")
    frase("crecimiento_poblacion_2021_2025_pct", "poblacion_2025", "The more populated provinces have grown more since 2021",
          "The more populated provinces have grown less since 2021")
    frase("indice_envejecimiento_2025", "poblacion_2025", "The more populated provinces are more aged",
          "The more populated provinces are less aged")
    frase("embalses_pct_llenado", "temp_media_c", "The warmer provinces have fuller reservoirs",
          "The warmer provinces have emptier reservoirs")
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
    hallazgo("Energy and climate", f"Demand is U-shaped against temperature (working days): lowest at {mn} °C "
             f"({tr.loc[mn, 'mean']:,.0f} MW), {(frio / tr.loc[mn, 'mean'] - 1) * 100:.0f}% higher in intense cold ({tr.index[0]} °C, "
             f"{frio:,.0f} MW) and {(calor / tr.loc[mn, 'mean'] - 1) * 100:.0f}% higher in heat ({tr.index[-1]} °C, {calor:,.0f} MW). "
             f"That is why the overall demand-temperature Spearman is weak ({g('demanda_electrica_mw', 'temp_media_nacional_c')}): the relationship is not linear.")
    traduccion(f"La demanda tiene forma de U frente a la temperatura (días laborables): es mínima en {mn} °C ({n_es(tr.loc[mn, 'mean'])} MW), "
               f"un {n_es((frio / tr.loc[mn, 'mean'] - 1) * 100)} % mayor con frío intenso ({tr.index[0]} °C, {n_es(frio)} MW) y un "
               f"{n_es((calor / tr.loc[mn, 'mean'] - 1) * 100)} % mayor con calor ({tr.index[-1]} °C, {n_es(calor)} MW). Por eso la correlación de Spearman "
               f"global entre demanda y temperatura es débil ({str(g('demanda_electrica_mw', 'temp_media_nacional_c')).replace('.', ',')}): la relación no es lineal.")
    pe, ps = g("precio_energia_eur_mwh", "generacion_eolica_mw"), g("precio_energia_eur_mwh", "generacion_solar_mw")
    hallazgo("Energy and climate", f"Price against generation: with wind rho = {pe} (the price {'falls' if pe < 0 else 'rises'} when there is "
             f"more wind) and with solar rho = {ps} ({'falls' if ps < 0 else 'rises'}; solar is highest in summer, when the price "
             "also tends to be higher, so it is not a causal relationship).")
    traduccion(f"Precio frente a generación: con la eólica rho = {str(pe).replace('.', ',')} (el precio {'baja' if pe < 0 else 'sube'} cuando hay más viento) y con la "
               f"solar rho = {str(ps).replace('.', ',')} ({'baja' if ps < 0 else 'sube'}; la solar es máxima en verano, cuando el precio también tiende a ser más alto, "
               "así que no es una relación causal).")
    lab = d[~d["fin_de_semana"]]["demanda_electrica_mw"].mean()
    fin = d[d["fin_de_semana"]]["demanda_electrica_mw"].mean()
    hallazgo("Energy and climate", f"Weekend demand is {abs(fin / lab - 1) * 100:.1f}% lower than on working days "
             f"({fin:,.0f} against {lab:,.0f} MW on average): industrial consumption matters.")
    traduccion(f"La demanda del fin de semana es un {n_es(abs(fin / lab - 1) * 100, 1)} % menor que la de los días laborables "
               f"({n_es(fin)} frente a {n_es(lab)} MW de media): el consumo industrial importa.")
    an = d.groupby("anio")["demanda_electrica_mw"].mean()
    hallazgo("Energy and climate", f"Mean yearly demand went from {an.iloc[0]:,.0f} MW in {an.index[0]} to {an.iloc[-1]:,.0f} MW in "
             f"{an.index[-1]} ({(an.iloc[-1] / an.iloc[0] - 1) * 100:+.1f}%); 2020 includes the effect of the pandemic.")
    traduccion(f"La demanda media anual pasó de {n_es(an.iloc[0])} MW en {an.index[0]} a {n_es(an.iloc[-1])} MW en {an.index[-1]} "
               f"({'+' if an.iloc[-1] >= an.iloc[0] else ''}{n_es((an.iloc[-1] / an.iloc[0] - 1) * 100, 1)} %); 2020 incluye el efecto de la pandemia.")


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
    hallazgo("Existing data centers", f"Only {n} of 52 provinces have any of the 72 registered data centers; "
             f"{', '.join(top3['provincia'])} concentrate {conc:.0f}%.")
    traduccion(f"Solo {n} de las 52 provincias tienen alguno de los 72 centros de datos registrados; "
               f"{', '.join(top3['provincia'])} concentran el {n_es(conc)} %.")
    sig = d[d.p_valor < 0.05]["variable"].tolist()
    sig = d[d.p_valor < 0.05]["variable"].tolist()
    clima_distingue = any("Temperatura" in v for v in sig)
    hallazgo("Existing data centers", f"Provinces with a data center differ significantly (Mann-Whitney, p < 0.05) in: "
             f"{', '.join(VARS_EN.get(v, v) for v in sig) if sig else 'no variable'}. "
             f"{'Temperature also tells them apart.' if clima_distingue else 'Temperature does not tell them apart: current data centers follow population and connectivity, not climate.'} "
             "With only 14 provinces having a data center this is a hint, not proof.")
    traduccion("Las provincias con centro de datos se diferencian de forma significativa (Mann-Whitney, p < 0,05) en: "
               f"{', '.join(sig) if sig else 'ninguna variable'}. "
               f"{'La temperatura también las distingue.' if clima_distingue else 'La temperatura no las distingue: los centros de datos actuales siguen a la población y a la conectividad, no al clima.'} "
               "Con solo 14 provincias que tienen un centro de datos, esto es una pista, no una prueba.")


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
    hallazgo("Exploratory ranking", "With equal weights (climate, land, connectivity and water) the best placed provinces are "
             f"{', '.join(out['provincia'].head(5))}. This is an example to explore, not a recommendation: energy, "
             "regulatory risk and the real weights are missing (Phase 5).")
    traduccion("Con pesos iguales (clima, suelo, conectividad y agua) las provincias mejor situadas son "
               f"{', '.join(out['provincia'].head(5))}. Es un ejemplo para explorar, no una recomendación: faltan la energía, "
               "el riesgo regulatorio y los pesos reales (Fase 5).")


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
    hallazgo("Quality", f"The provincial consumption coefficients behave like population shares (Pearson correlation "
             f"{r:.4f} with the population of {len(x)} provinces): provincial demand is a proportional split, not an "
             "independent measurement. That is why demand per inhabitant is almost constant (~5.3 MWh).")
    traduccion(f"Los coeficientes de consumo provinciales se comportan como cuotas de población (correlación de Pearson {n_es(r, 4)} con la población de {len(x)} provincias): "
               "la demanda provincial es un reparto proporcional, no una medición independiente. Por eso la demanda por habitante es casi constante (~5,3 MWh).")
    pd.DataFrame(HALLAZGOS).to_csv(OUT / "hallazgos_clave.csv", index=False, encoding="utf-8")
    print(f"  hallazgos_clave: {len(HALLAZGOS)}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
