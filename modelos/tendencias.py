"""
Fase 5 · Paso 2 - Tendencias por provincia de todas las series temporales del warehouse.

Qué hace : para cada variable con serie temporal (suelo, paro, población, envejecimiento, estudios superiores, fibra,
           5G, temperatura, días de calor extremo) calcula, por provincia, la PENDIENTE de Theil-Sen (mediana de las
           pendientes de todos los pares de puntos: robusta a datos raros y válida con pocos puntos) y el test de
           MANN-KENDALL (¿la tendencia es real o ruido?) con su p-valor. No es un modelo entrenado: es estadística.
           Además compara cada provincia con la mediana nacional y etiqueta la fiabilidad según nº de puntos y p-valor.
Entrada  : data/warehouse/parquet/fact_*.parquet
Salida   : data/analysis/{csv,parquet}/tendencias_provincia.*  (formato largo: 1 fila por provincia y variable)
Ejecutar : .venv\\Scripts\\python.exe modelos/tendencias.py
Requiere : pandas, pyarrow, scipy
Limitación (se dice en la exposición): con 4-7 puntos la tendencia es orientativa; embalses y CPDs no tienen serie.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, theilslopes

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse" / "parquet"
OUT = ROOT / "data" / "analysis"
ALFA = 0.05          # nivel de significación del test de Mann-Kendall
MIN_PUNTOS = 5       # con menos puntos la tendencia se marca como "orientativa"


def _fecha(tk: pd.Series) -> pd.Series:
    """tiempo_key (AAAAMMDD) -> año decimal, para que la pendiente salga 'por año' aunque la serie sea trimestral."""
    f = pd.to_datetime(tk.astype(int).astype(str), format="%Y%m%d")
    return f.dt.year + (f.dt.day_of_year - 1) / 365.25


# ------------------------------------------------------------------------------- series (provincia_key, x, valor)
def series() -> dict:
    """Construye cada serie en formato (provincia_key, x=año decimal, y=valor) y dice su unidad y etiqueta."""
    s = {}
    suelo = pd.read_parquet(WH / "fact_suelo_provincia_anio.parquet")
    s["precio_suelo_eur_m2"] = (suelo.rename(columns={"precio_eur_m2": "y"}), "€/m²", "Precio del suelo industrial")
    tel = pd.read_parquet(WH / "fact_telecom_provincia_anio.parquet")
    for col, ud, et in [("lineas_ftth", "líneas", "Líneas de fibra (FTTH)"), ("penetracion_ftth_pct", "pp", "Penetración de fibra"),
                        ("estaciones_5g", "estaciones", "Estaciones 5G")]:
        s[col] = (tel.rename(columns={col: "y"}), ud, et)
    env = pd.read_parquet(WH / "fact_envejecimiento_provincia_anio.parquet")
    s["indice_envejecimiento"] = (env.rename(columns={"indice_envejecimiento": "y"}), "índice", "Índice de envejecimiento")
    paro = pd.read_parquet(WH / "fact_paro_provincia_trim.parquet")
    paro = paro[(paro["indicador"] == "tasa_paro") & (paro["sexo"] == "Ambos sexos")]
    s["tasa_paro_pct"] = (paro.rename(columns={"valor_pct": "y"}), "pp", "Tasa de paro")
    pob = pd.read_parquet(WH / "fact_poblacion_provincia_trim.parquet")
    pob = pob[(pob["sexo"] == "Total") & (pob["nacionalidad"] == "Total") & (pob["lugar_nacimiento"] == "Total")]
    s["poblacion"] = (pob.rename(columns={"poblacion": "y"}), "personas", "Población")
    est = pd.read_parquet(WH / "fact_estudios_provincia_anio.parquet")
    est = est[(est["sexo"] == "Total") & (est["pais_nacimiento"] == "Total")]
    piv = est.pivot_table(index=["provincia_key", "tiempo_key"], columns="nivel_estudios", values="personas_15mas").reset_index()
    piv["y"] = 100 * piv["Educación superior"] / piv["Total"]
    s["pct_estudios_superiores"] = (piv, "pp", "Estudios superiores (% de 15+)")
    clima = pd.read_parquet(WH / "fact_clima_provincia_mes.parquet")
    clima["anio"] = clima["tiempo_key"] // 10000
    t = clima.groupby(["provincia_key", "anio"], as_index=False).agg(y=("temp_media", "mean"))
    t["tiempo_key"] = t["anio"] * 10000 + 701                       # mitad del año como fecha de referencia
    s["temp_media_c"] = (t, "°C", "Temperatura media anual")
    d = clima.groupby(["provincia_key", "anio"], as_index=False).agg(calor=("dias_calor_extremo_estaciones", "sum"),
                                                                     est=("n_estaciones", "mean"))
    d["y"], d["tiempo_key"] = d["calor"] / d["est"], d["anio"] * 10000 + 701
    s["dias_calor_extremo"] = (d, "días/estación", "Días de calor extremo")
    return s


# ------------------------------------------------------------------------------------------------ estadística
def tendencia(x: np.ndarray, y: np.ndarray) -> dict:
    """Pendiente de Theil-Sen (unidades por año) + p-valor de Mann-Kendall (Kendall tau entre tiempo y valor)."""
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    n = len(y)
    if n < 3 or np.ptp(y) == 0:
        return {"n_puntos": n, "pendiente": 0.0 if n >= 3 else np.nan, "p_valor": 1.0 if n >= 3 else np.nan,
                "nivel_medio": float(np.median(y)) if n else np.nan}
    pend = theilslopes(y, x)[0]
    tau, p = kendalltau(x, y)
    return {"n_puntos": n, "pendiente": float(pend), "p_valor": float(p), "nivel_medio": float(np.median(y))}


def fiabilidad(n: int, p: float) -> str:
    """Etiqueta que enseñará el chatbot: cuánto fiarse de la tendencia."""
    if n < 3 or np.isnan(p):
        return "sin datos suficientes"
    if n < MIN_PUNTOS:
        return "orientativa (pocos puntos)"
    return "significativa" if p < ALFA else "no concluyente (puede ser ruido)"


def calcular() -> pd.DataFrame:
    """Tabla larga: provincia x variable con pendiente, % relativo, p-valor, dirección y comparación con España."""
    prov = pd.read_parquet(WH / "dim_provincia.parquet")[["provincia_key", "provincia"]]
    filas = []
    for var, (df, unidad, etiqueta) in series().items():
        df = df.assign(x=_fecha(df["tiempo_key"]))
        for pk, g in df.groupby("provincia_key"):
            r = tendencia(g["x"].to_numpy(float), g["y"].to_numpy(float))
            filas.append({"provincia_key": pk, "variable": var, "etiqueta": etiqueta, "unidad": unidad, **r,
                          "anio_ini": int(g["x"].min()), "anio_fin": int(g["x"].max())})
    t = pd.DataFrame(filas).merge(prov, on="provincia_key", how="left")
    # % relativo al nivel de la propia provincia (solo tiene sentido si el nivel no es 0) y diferencia con la mediana nacional
    t["pendiente_rel_pct_anual"] = 100 * t["pendiente"] / t["nivel_medio"].abs().replace(0, np.nan)
    t["mediana_nacional_pendiente"] = t.groupby("variable")["pendiente"].transform("median")
    t["dif_vs_mediana_nacional"] = t["pendiente"] - t["mediana_nacional_pendiente"]
    t["fiabilidad"] = [fiabilidad(n, p) for n, p in zip(t["n_puntos"], t["p_valor"])]
    t["direccion"] = np.where(t["fiabilidad"].str.startswith("significativa") | t["fiabilidad"].str.startswith("orientativa"),
                              np.where(t["pendiente"] > 0, "sube", np.where(t["pendiente"] < 0, "baja", "estable")), "estable")
    cols = ["provincia_key", "provincia", "variable", "etiqueta", "unidad", "anio_ini", "anio_fin", "n_puntos", "nivel_medio",
            "pendiente", "pendiente_rel_pct_anual", "p_valor", "direccion", "fiabilidad", "mediana_nacional_pendiente",
            "dif_vs_mediana_nacional"]
    return t[cols].sort_values(["variable", "provincia"]).reset_index(drop=True)


def main() -> None:
    t = calcular()
    for fmt in ("parquet", "csv"):
        (OUT / fmt).mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / "parquet" / "tendencias_provincia.parquet", index=False)
    t.to_csv(OUT / "csv" / "tendencias_provincia.csv", index=False, encoding="utf-8-sig")
    print(f"tendencias_provincia: {len(t)} filas, {t['variable'].nunique()} variables, {t['provincia_key'].nunique()} provincias")
    res = t.groupby("variable").agg(n_puntos=("n_puntos", "median"), mediana_pend=("pendiente", "median"),
                                    pct_significativas=("fiabilidad", lambda s: 100 * (s == "significativa").mean()))
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
