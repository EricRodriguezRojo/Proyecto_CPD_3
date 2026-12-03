"""
ETL - Limpieza y transformación de los datasets de Red Eléctrica (ESIOS) -> .parquet

Entrada  : data/raw/red_electrica/*.csv  +  data/raw/provincias/coeficientes_consumo_provincial.csv
Salida   : data/clean/*.parquet

Qué hace:
  1. Lee los CSV (quita BOM, tipa columnas) y une 2024 + 2025.
  2. Fechas: se pasan a UTC para eliminar el problema del cambio de hora (DST) y
     se guarda también la hora local de Madrid.
  3. Limpieza: duplicados, rejilla temporal completa (detecta huecos), interpolación
     temporal de huecos cortos, marcado de outliers (IQR por mes y hora). Los outliers
     NO se borran: un pico de demanda es real e importante para un CPD.
  4. Variables temporales (tip profe): fecha, día, hora, mes, año, día de la semana,
     fin de semana, estación.
  5. Diferencia respecto al mismo día (tip profe): vs mismo día del año anterior
     y vs mismo día de la semana del año anterior (364 días, respeta laborable/finde).
  6. Desviaciones respecto a la media mensual de cada año (tip profe).
  7. Reparto de la demanda peninsular por provincias con los coeficientes.

Ejecutar desde la raíz del proyecto:   python etl/limpieza_red_electrica.py
Requiere: pandas, pyarrow
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW_RE = RAW / "red_electrica"
CLEAN = ROOT / "data" / "clean"
COEF_CSV = RAW / "provincias" / "coeficientes_consumo_provincial.csv"

TZ = "Europe/Madrid"
MAX_GAP_INTERPOLAR = 3  # nº máximo de periodos seguidos que se interpolan

ESTACIONES = {12: "invierno", 1: "invierno", 2: "invierno",
              3: "primavera", 4: "primavera", 5: "primavera",
              6: "verano", 7: "verano", 8: "verano",
              9: "otoño", 10: "otoño", 11: "otoño"}
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


# ----------------------------------------------------------------------------- carga
def cargar(prefijo: str) -> pd.DataFrame:
    """Lee y concatena todos los años de un dataset (ej. 'dataset_demanda_electrica')."""
    ficheros = sorted(RAW_RE.glob(f"{prefijo}_*.csv"))
    if not ficheros:
        raise FileNotFoundError(f"No hay ficheros {prefijo}_*.csv en {RAW_RE}")
    df = pd.concat((pd.read_csv(f, encoding="utf-8-sig") for f in ficheros), ignore_index=True)
    df = df.rename(columns={"Valor": "valor", "Fecha": "fecha_raw", "Zona_Geografica": "zona"})
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    # utc=True resuelve los offsets +01:00/+02:00 -> sin horas repetidas ni saltos por DST
    df["fecha_utc"] = pd.to_datetime(df["fecha_raw"], utc=True, errors="coerce")
    df["zona"] = df["zona"].astype(str).str.strip()
    return df.drop(columns="fecha_raw")


# --------------------------------------------------------------------------- limpieza
def limpiar(df: pd.DataFrame, freq: str, nombre: str) -> tuple[pd.DataFrame, dict]:
    """Duplicados, huecos, interpolación y outliers. Devuelve df + informe de calidad."""
    informe = {"dataset": nombre, "filas_raw": len(df)}

    informe["fechas_invalidas"] = int(df["fecha_utc"].isna().sum())
    df = df.dropna(subset=["fecha_utc"])

    informe["duplicados"] = int(df.duplicated(["fecha_utc", "zona"]).sum())
    df = df.drop_duplicates(["fecha_utc", "zona"], keep="first")

    partes = []
    for zona, g in df.groupby("zona"):
        g = g.set_index("fecha_utc").sort_index()
        # Si viene a 15 min (o mezclado 15min/1h) se agrega a la frecuencia objetivo
        g = g[["valor"]].resample(freq).mean()
        rejilla = pd.date_range(g.index.min(), g.index.max(), freq=freq, tz="UTC")
        g = g.reindex(rejilla)
        g["imputado"] = g["valor"].isna()
        g["valor"] = g["valor"].interpolate(method="time", limit=MAX_GAP_INTERPOLAR,
                                            limit_area="inside")
        g["zona"] = zona
        partes.append(g)
    out = pd.concat(partes).rename_axis("fecha_utc").reset_index()

    informe["huecos_rellenados"] = int((out["imputado"] & out["valor"].notna()).sum())
    informe["nulos_restantes"] = int(out["valor"].isna().sum())
    out = out.dropna(subset=["valor"])
    informe["filas_clean"] = len(out)
    return out, informe


def marcar_outliers(df: pd.DataFrame, col: str = "valor", k: float = 3.0) -> pd.DataFrame:
    """Outlier si cae fuera de [Q1 - k·IQR, Q3 + k·IQR] dentro de su (zona, mes, hora)."""
    g = df.groupby(["zona", "mes", "hora"])[col]
    q1, q3 = g.transform("quantile", 0.25), g.transform("quantile", 0.75)
    iqr = q3 - q1
    df["es_outlier"] = (df[col] < q1 - k * iqr) | (df[col] > q3 + k * iqr)
    return df


# ------------------------------------------------------------------ features temporales
def features_tiempo(df: pd.DataFrame) -> pd.DataFrame:
    local = df["fecha_utc"].dt.tz_convert(TZ)
    df["fecha_local"] = local
    df["fecha"] = local.dt.date.astype("datetime64[ns]")
    df["anio"] = local.dt.year.astype("int16")
    df["mes"] = local.dt.month.astype("int8")
    df["dia"] = local.dt.day.astype("int8")
    df["hora"] = local.dt.hour.astype("int8")
    df["dia_semana_num"] = local.dt.dayofweek.astype("int8")
    df["dia_semana"] = df["dia_semana_num"].map(dict(enumerate(DIAS)))
    df["es_finde"] = df["dia_semana_num"] >= 5
    df["estacion"] = df["mes"].map(ESTACIONES)
    return df


def features_tiempo_diario(df: pd.DataFrame) -> pd.DataFrame:
    f = df["fecha"]
    df["anio"] = f.dt.year.astype("int16")
    df["mes"] = f.dt.month.astype("int8")
    df["dia"] = f.dt.day.astype("int8")
    df["dia_semana_num"] = f.dt.dayofweek.astype("int8")
    df["dia_semana"] = df["dia_semana_num"].map(dict(enumerate(DIAS)))
    df["es_finde"] = df["dia_semana_num"] >= 5
    df["estacion"] = df["mes"].map(ESTACIONES)
    return df


# --------------------------------------------------- comparativas y desviaciones (tips)
def desviacion_mensual(df: pd.DataFrame, col: str, keys: list[str]) -> pd.DataFrame:
    """Desviación de cada registro respecto a la media de su mes (dentro de su año)."""
    g = df.groupby(keys + ["anio", "mes"])[col]
    media, std = g.transform("mean"), g.transform("std")
    df[f"{col}_media_mes"] = media
    df[f"{col}_desv_mes"] = df[col] - media
    df[f"{col}_desv_mes_pct"] = (df[col] / media - 1) * 100
    df[f"{col}_zscore_mes"] = (df[col] - media) / std.replace(0, np.nan)
    return df


def diff_mismo_dia(df: pd.DataFrame, col: str, keys: list[str], tcol: str) -> pd.DataFrame:
    """
    Diferencia respecto al mismo día:
      *_vs_anio_ant      -> misma fecha del año anterior (ej. 15/03/2025 vs 15/03/2024)
      *_vs_semana_anio_ant -> mismo día de la semana del año anterior (t - 364 días)
    """
    base = df[keys + [tcol, col]]
    for sufijo, desfase in [("anio_ant", pd.DateOffset(years=1)),
                            ("semana_anio_ant", pd.Timedelta(days=364))]:
        ref = base.copy()
        ref[tcol] = ref[tcol] + desfase  # el valor de hace un año "se mueve" a hoy
        ref = ref.drop_duplicates(keys + [tcol]).rename(columns={col: f"{col}_{sufijo}"})
        df = df.merge(ref, on=keys + [tcol], how="left")
        df[f"diff_vs_{sufijo}"] = df[col] - df[f"{col}_{sufijo}"]
        df[f"diff_vs_{sufijo}_pct"] = (df[col] / df[f"{col}_{sufijo}"] - 1) * 100
    return df


# --------------------------------------------------------------------- pipelines
def procesar_demanda(coef: pd.DataFrame) -> list[dict]:
    raw = cargar("dataset_demanda_electrica")
    df, inf = limpiar(raw, "h", "demanda")
    df = features_tiempo(df)
    df = marcar_outliers(df)
    inf["outliers_marcados"] = int(df["es_outlier"].sum())

    # Valor ESIOS = MW medios en la hora -> energía de esa hora en MWh
    df = df.rename(columns={"valor": "demanda_mwh"}).drop(columns="zona")

    # ---- Península horaria
    hor = desviacion_mensual(df.assign(_k=1), "demanda_mwh", ["_k"])
    hor = diff_mismo_dia(hor, "demanda_mwh", ["_k"], "fecha_utc").drop(columns="_k")
    hor.to_parquet(CLEAN / "demanda_peninsula_horaria.parquet", index=False)

    # ---- Península diaria
    dia = (df.groupby("fecha")
             .agg(demanda_mwh=("demanda_mwh", "sum"),
                  demanda_media_mw=("demanda_mwh", "mean"),
                  demanda_pico_mw=("demanda_mwh", "max"),
                  demanda_valle_mw=("demanda_mwh", "min"),
                  n_horas=("demanda_mwh", "size"),   # 23/25 en días de cambio de hora
                  horas_imputadas=("imputado", "sum"),
                  horas_outlier=("es_outlier", "sum"))
             .reset_index())
    dia = features_tiempo_diario(dia)
    dia = desviacion_mensual(dia.assign(_k=1), "demanda_mwh", ["_k"])
    dia = diff_mismo_dia(dia, "demanda_mwh", ["_k"], "fecha").drop(columns="_k")
    dia.to_parquet(CLEAN / "demanda_peninsula_diaria.parquet", index=False)

    # ---- Provincial diaria (demanda peninsular x coeficiente)
    base_d = dia[["fecha", "anio", "mes", "dia", "dia_semana_num", "dia_semana",
                  "es_finde", "estacion", "demanda_mwh", "demanda_pico_mw"]]
    prov_d = base_d.merge(coef, how="cross")
    prov_d["demanda_provincia_mwh"] = prov_d["demanda_mwh"] * prov_d["coeficiente"]
    prov_d["pico_provincia_mw"] = prov_d["demanda_pico_mw"] * prov_d["coeficiente"]
    prov_d = prov_d.rename(columns={"demanda_mwh": "demanda_peninsula_mwh",
                                    "demanda_pico_mw": "pico_peninsula_mw"})
    prov_d = desviacion_mensual(prov_d, "demanda_provincia_mwh", ["provincia"])
    prov_d = diff_mismo_dia(prov_d, "demanda_provincia_mwh", ["provincia"], "fecha")
    prov_d["provincia"] = prov_d["provincia"].astype("category")
    prov_d.to_parquet(CLEAN / "demanda_provincial_diaria.parquet", index=False)

    # ---- Provincial horaria (sin comparativas para no inflar el fichero)
    base_h = df[["fecha_utc", "fecha_local", "fecha", "anio", "mes", "dia", "hora",
                 "dia_semana", "es_finde", "estacion", "demanda_mwh", "imputado", "es_outlier"]]
    prov_h = base_h.merge(coef, how="cross")
    prov_h["demanda_provincia_mwh"] = prov_h["demanda_mwh"] * prov_h["coeficiente"]
    prov_h = prov_h.rename(columns={"demanda_mwh": "demanda_peninsula_mwh"})
    prov_h["provincia"] = prov_h["provincia"].astype("category")
    prov_h.to_parquet(CLEAN / "demanda_provincial_horaria.parquet", index=False)

    # Validación: la suma provincial debe reproducir la peninsular
    check = prov_d.groupby("fecha", observed=True)["demanda_provincia_mwh"].sum()
    err = (check / dia.set_index("fecha")["demanda_mwh"] - 1).abs().max()
    inf["error_max_reparto_pct"] = round(float(err) * 100, 4)
    return [inf]


def procesar_generico(prefijo: str, nombre: str, col: str, zonas=None) -> dict:
    """Precio / eólica / solar: limpieza + features + desviaciones, a frecuencia horaria."""
    raw = cargar(prefijo)
    if zonas:
        raw = raw[raw["zona"].isin(zonas)]
    df, inf = limpiar(raw, "h", nombre)
    df = features_tiempo(df)
    df = marcar_outliers(df)
    inf["outliers_marcados"] = int(df["es_outlier"].sum())
    inf["valores_negativos"] = int((df["valor"] < 0).sum())
    df = df.rename(columns={"valor": col})
    df = desviacion_mensual(df, col, ["zona"])
    df = diff_mismo_dia(df, col, ["zona"], "fecha_utc")
    df["zona"] = df["zona"].astype("category")
    df.to_parquet(CLEAN / f"{nombre}_horaria.parquet", index=False)
    return inf


def main() -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)
    coef = pd.read_csv(COEF_CSV, encoding="utf-8")[["provincia", "coeficiente"]]
    print(f"Coeficientes: {len(coef)} provincias, suma = {coef['coeficiente'].sum():.5f}")

    informes = procesar_demanda(coef)
    informes.append(procesar_generico("dataset_precio_energia", "precio_energia", "precio_eur_mwh"))
    informes.append(procesar_generico("dataset_generacion_eolica", "generacion_eolica", "eolica"))
    informes.append(procesar_generico("dataset_generacion_solar", "generacion_solar", "solar"))

    rep = pd.DataFrame(informes)
    rep.to_csv(CLEAN / "informe_calidad_red_electrica.csv", index=False)
    print(rep.to_string(index=False))
    for f in sorted(CLEAN.glob("*.parquet")):
        print(f"  {f.name:45s} {f.stat().st_size / 1e6:6.2f} MB")
    exportar_csv()


def exportar_csv() -> None:
    """Copia en CSV de cada parquet (data/clean/csv) para abrirlo y revisarlo en Excel.
    Formato Excel en español: separador ';', decimal ',', UTF-8 con BOM (tildes OK)."""
    destino = CLEAN / "csv"
    destino.mkdir(exist_ok=True)
    for f in sorted(CLEAN.glob("*.parquet")):
        df = pd.read_parquet(f)
        for c in df.select_dtypes("datetimetz").columns:   # Excel no entiende "+01:00"
            df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        salida = destino / f"{f.stem}.csv"
        df.to_csv(salida, index=False, sep=";", decimal=",", encoding="utf-8-sig",
                  float_format="%.5f", date_format="%Y-%m-%d")
        print(f"  csv/{salida.name:41s} {salida.stat().st_size / 1e6:6.2f} MB  ({len(df):,} filas)")


if __name__ == "__main__":
    main()
