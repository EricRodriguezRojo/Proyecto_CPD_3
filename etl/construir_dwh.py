"""
Construcción del Data Warehouse (esquema en estrella) a partir de las capas clean + tabla maestra.

Entrada  : data/clean/parquet/<tema>/*.parquet y data/clean/parquet/territorio/*.parquet
Salida   : data/warehouse/cpd_dwh.duckdb            (base de datos DuckDB, consultable con SQL)
           data/warehouse/{csv,parquet}/<tabla>.*   (las mismas tablas para pandas / Streamlit)

Modelo (resumen):
  Dimensiones : dim_tiempo, dim_provincia, dim_municipio, dim_cpd_existente, dim_ixp
  Hechos      : fact_energia_horaria, fact_clima_provincia_mes, fact_suelo_provincia_anio,
                fact_telecom_provincia_anio, fact_agua_provincia, fact_demografia_municipio_anio
  Vistas finales: analytic_municipio_features (1 fila/municipio) y analytic_provincia_features (1 fila/provincia)

Convención de claves de tiempo: tiempo_key = AAAAMMDD de la fecha; los hechos anuales usan el 1 de enero
(AAAA0101) y los mensuales el día 1 del mes (AAAAMM01).
Los municipios con nombre homónimo en el INE no se pueden asignar sin ambigüedad y no entran en los hechos.

Ejecutar desde la raíz:   python etl/construir_dwh.py
Requiere: pandas, pyarrow, duckdb  (y haber ejecutado antes limpieza_datasets.py y territorio.py)
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpieza_datasets import ESTACIONES, DIAS  # noqa: E402
from territorio import cod_provincia            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "clean" / "parquet"
WH = ROOT / "data" / "warehouse"
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
         "octubre", "noviembre", "diciembre"]


def leer(ruta: str) -> pd.DataFrame:
    return pd.read_parquet(P / ruta)


def con_provincia(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Añade provincia_key (código INE de provincia como entero) y avisa de nombres sin reconocer."""
    cod = cod_provincia(df[col])
    sin = df.loc[cod.isna(), col].unique().tolist()
    if sin:
        print(f"   (aviso) '{col}' sin provincia reconocida, se descartan: {sin}")
    df = df.assign(provincia_key=cod).dropna(subset=["provincia_key"])
    df["provincia_key"] = df["provincia_key"].astype(int)
    return df


# ----------------------------------------------------------------------------- dimensiones
def dim_tiempo() -> pd.DataFrame:
    """Una fila por día 2020-2026 con año, trimestre, mes, día de la semana, fin de semana y estación."""
    f = pd.DataFrame({"fecha": pd.date_range("2020-01-01", "2026-12-31", freq="D")})
    f["tiempo_key"] = f["fecha"].dt.strftime("%Y%m%d").astype(int)
    f["anio"], f["trimestre"], f["mes"], f["dia"] = f.fecha.dt.year, f.fecha.dt.quarter, f.fecha.dt.month, f.fecha.dt.day
    f["nombre_mes"] = f["mes"].map(lambda m: MESES[m - 1])
    f["dia_semana"] = f.fecha.dt.dayofweek.map(dict(enumerate(DIAS)))
    f["fin_de_semana"] = f.fecha.dt.dayofweek >= 5
    f["estacion"] = f["mes"].map(ESTACIONES)
    return f[["tiempo_key", "fecha", "anio", "trimestre", "mes", "nombre_mes", "dia", "dia_semana",
              "fin_de_semana", "estacion"]]


def dim_provincia() -> pd.DataFrame:
    p = leer("territorio/provincias_maestra.parquet")
    p.insert(0, "provincia_key", p["cod_provincia"].astype(int))
    return p


def dim_municipio() -> pd.DataFrame:
    m = leer("territorio/municipios_maestra.parquet")
    m.insert(0, "municipio_key", np.arange(1, len(m) + 1))
    m["provincia_key"] = m["cod_provincia"].astype(int)
    return m[["municipio_key", "cod_ine", "municipio", "provincia_key", "homonimo", "en_demografia_ine"]]


# ----------------------------------------------------------------------------- hechos
def fact_energia_horaria() -> pd.DataFrame:
    """Une demanda, eólica, solar y precio por instante UTC (52.608 horas)."""
    base = None
    for tema, col in [("demanda_electrica", "demanda_electrica_mw"), ("generacion_eolica", "generacion_eolica_mw"),
                      ("generacion_solar", "generacion_solar_mw"), ("precio_energia", "precio_energia_eur_mwh")]:
        d = leer(f"energia/{tema}/{tema}.parquet")
        d = d[["fecha_utc", "fecha_local", col, "outlier"]].rename(columns={"outlier": f"outlier_{tema}"})
        base = d if base is None else base.merge(d.drop(columns="fecha_local"), on="fecha_utc", how="outer")
    base["tiempo_key"] = base["fecha_local"].dt.strftime("%Y%m%d").astype(int)
    base["hora"] = base["fecha_local"].dt.hour
    base["fecha_utc"] = base["fecha_utc"].dt.tz_convert("UTC").dt.tz_localize(None)
    return base.drop(columns="fecha_local")


def fact_demanda_provincia_dia() -> pd.DataFrame:
    """Demanda diaria por provincia = demanda peninsular x coeficiente de consumo provincial (nota del equipo)."""
    d = leer("energia/demanda_electrica/demanda_provincial_diaria.parquet")
    d = con_provincia(d, "provincia")
    d["tiempo_key"] = d["fecha"].dt.strftime("%Y%m%d").astype(int)
    return d[["provincia_key", "tiempo_key", "coeficiente", "demanda_provincia_mwh"]]


def fact_clima_provincia_mes() -> pd.DataFrame:
    c = con_provincia(leer("clima/clima_provincia_mensual.parquet"), "provincia")
    # varios nombres para la misma provincia (BALEARES / ILLES BALEARS, STA. CRUZ...) -> se fusionan
    w = c["n_estaciones"]
    for col in ["temp_media", "temp_max", "temp_min", "hum_media", "viento_medio"]:
        c[col] = c[col] * w
    g = c.groupby(["provincia_key", "anio", "mes"], as_index=False).agg(
        temp_media=("temp_media", "sum"), temp_max=("temp_max", "sum"), temp_min=("temp_min", "sum"),
        hum_media=("hum_media", "sum"), viento_medio=("viento_medio", "sum"),
        temp_max_abs=("temp_max_abs", "max"), precip_suma_estaciones_mm=("precip_suma_estaciones_mm", "sum"),
        dias_calor_extremo_estaciones=("dias_calor_extremo_estaciones", "sum"), n_estaciones=("n_estaciones", "sum"))
    for col in ["temp_media", "temp_max", "temp_min", "hum_media", "viento_medio"]:
        g[col] = (g[col] / g["n_estaciones"]).round(2)
    g["tiempo_key"] = g["anio"] * 10000 + g["mes"] * 100 + 1
    return g.drop(columns=["anio", "mes"])


def fact_suelo_provincia_anio() -> pd.DataFrame:
    s = leer("suelo/precio_suelo_anual_2021_2025.parquet")
    u = leer("suelo/precio_suelo_trimestral.parquet")[["territorio", "uniprovincial"]].drop_duplicates()
    s = s.merge(u, on="territorio")
    s = s[(s["nivel"] == "provincia") | s["uniprovincial"]]     # CCAA multiprovincia y total nacional fuera
    s = con_provincia(s, "territorio")
    s["tiempo_key"] = s["anio"] * 10000 + 101
    return s[["provincia_key", "tiempo_key", "precio_eur_m2", "trimestres_validos"]]


def fact_telecom_provincia_anio() -> pd.DataFrame:
    f = con_provincia(leer("telecomunicaciones/fibra_ftth_provincial.parquet"), "provincia")
    e = con_provincia(leer("telecomunicaciones/estaciones_base_provincial.parquet"), "provincia")
    e = e.pivot_table(index=["provincia_key", "anio"], columns="tipo_estacion_base", values="estaciones_base",
                      aggfunc="sum").reset_index()
    e.columns = ["provincia_key", "anio"] + ["estaciones_" + str(c).lower().replace(" ", "_") for c in e.columns[2:]]
    a = con_provincia(leer("telecomunicaciones/accesos_instalados_provincial.parquet"), "provincia")
    a["tecnologia_acceso"] = a["tecnologia_acceso"].fillna("otros").str.replace("Accesos instalados ", "", regex=False)
    a = a.pivot_table(index=["provincia_key", "anio"], columns="tecnologia_acceso", values="lineas_accesos",
                      aggfunc="sum").reset_index()
    a.columns = ["provincia_key", "anio"] + ["accesos_" + str(c).lower().replace(" ", "_").replace(".", "") for c in a.columns[2:]]
    t = f.merge(e, on=["provincia_key", "anio"], how="outer").merge(a, on=["provincia_key", "anio"], how="outer")
    t["tiempo_key"] = t["anio"] * 10000 + 101
    return t.drop(columns=["anio", "provincia"])


def fact_agua_provincia() -> pd.DataFrame:
    """Embalses MITECO (foto de la última semana) agregados por provincia, ponderando por capacidad."""
    e = con_provincia(leer("agua/embalses_semana.parquet"), "provincia")
    g = e.groupby("provincia_key").apply(lambda d: pd.Series({
        "tiempo_key": int(d["fecha"].max().strftime("%Y%m%d")), "n_embalses": len(d),
        "capacidad_hm3": d["capacidad_hm3"].sum(), "volumen_hm3": d["volumen_hm3"].sum(),
        "media10_pct": np.average(d["media_10_anios_porcentaje"], weights=d["capacidad_hm3"])}), include_groups=False)
    g["pct_llenado"] = (g["volumen_hm3"] / g["capacidad_hm3"] * 100).round(2)
    g["anomalia_pct"] = (g["pct_llenado"] - g["media10_pct"]).round(2)
    return g.reset_index()


def fact_demografia_municipio_anio(enlace: pd.DataFrame) -> pd.DataFrame:
    """Población (total, hombres, mujeres) por municipio y año + % con estudios superiores (2024)."""
    enlace = enlace.dropna(subset=["cod_ine"])[["nombre_ine", "cod_ine"]]
    p = leer("demografia/poblacion_municipio.parquet")
    p = p[p["n_homonimo"] == 0].merge(enlace, left_on="municipio", right_on="nombre_ine")
    w = p.pivot_table(index=["cod_ine", "anio"], columns="sexo", values="poblacion", aggfunc="first").reset_index()
    w = w.rename(columns={"Total": "poblacion_total", "Hombres": "poblacion_hombres", "Mujeres": "poblacion_mujeres"})
    w["pct_mujeres"] = (w["poblacion_mujeres"] / w["poblacion_total"] * 100).round(2)
    # nivel educativo: % de población 15+ con formación superior (FP superior, grado, máster, doctorado)
    n = leer("demografia/nivel_educativo.parquet")
    n = n[(n["n_homonimo"] == 0) & (n["sexo"] == "Total") & (n["nacionalidad"] == "Total")]
    n = n.merge(enlace, left_on="municipio", right_on="nombre_ine")
    sup = n["nivel_estudios"].str.contains("Grados universitarios|Másteres|Doctorado|grado superior", regex=True)
    tot = n[n["nivel_estudios"] == "Total"].groupby(["cod_ine", "anio"])["poblacion"].first()
    superior = n[sup].groupby(["cod_ine", "anio"])["poblacion"].sum()
    edu = (superior / tot * 100).round(2).rename("pct_estudios_superiores").reset_index()
    w = w.merge(edu, on=["cod_ine", "anio"], how="left")
    w["tiempo_key"] = w["anio"] * 10000 + 101
    return w.drop(columns="anio")


# --- demografía provincial (ficheros INE por provincia de la 2ª descarga de Drive). Solo filas de ambito = provincia:
# el total nacional y las CCAA se quedan en la capa clean para no mezclar niveles en una misma tabla de hechos.
def _provincias_demo(nombre: str) -> pd.DataFrame:
    d = leer(f"demografia/{nombre}.parquet")
    d = d[d["ambito"] == "provincia"].copy()
    d["provincia_key"] = d["cod_provincia"].astype(int)
    return d


def fact_poblacion_provincia_trim() -> pd.DataFrame:
    """Población por provincia, sexo, nacionalidad y lugar de nacimiento; un dato por trimestre (2020-2026)."""
    d = _provincias_demo("poblacion_provincia_trimestral")
    d["tiempo_key"] = d["fecha"].dt.strftime("%Y%m%d").astype(int)
    return d[["provincia_key", "tiempo_key", "sexo", "nacionalidad", "lugar_nacimiento", "poblacion"]]


def fact_paro_provincia_trim() -> pd.DataFrame:
    """Tasas de actividad, empleo y paro (%) por provincia y sexo, trimestrales (2020 T4 - 2026 T3)."""
    d = _provincias_demo("paro_provincia_trimestral")
    d["tiempo_key"] = d["anio"] * 10000 + (d["trimestre"].str[1].astype(int) - 1) * 300 + 101
    return d[["provincia_key", "tiempo_key", "indicador", "sexo", "valor_pct"]]


def fact_estudios_provincia_anio() -> pd.DataFrame:
    """Personas de 15+ años por provincia, sexo, nivel de estudios y país de nacimiento (2021-2024)."""
    d = _provincias_demo("nivel_estudios_provincia")
    d["tiempo_key"] = d["anio"] * 10000 + 101
    return d[["provincia_key", "tiempo_key", "sexo", "nivel_estudios", "pais_nacimiento", "personas_15mas"]]


def fact_envejecimiento_provincia_anio() -> pd.DataFrame:
    """Índice de envejecimiento por provincia y año (2020-2026)."""
    d = _provincias_demo("envejecimiento_provincia")
    d["tiempo_key"] = d["anio"] * 10000 + 101
    return d[["provincia_key", "tiempo_key", "indice_envejecimiento"]]


# ----------------------------------------------------------------------------- DuckDB
DDL = """
CREATE TABLE dim_tiempo(tiempo_key INTEGER PRIMARY KEY, fecha DATE, anio INT, trimestre INT, mes INT,
    nombre_mes VARCHAR, dia INT, dia_semana VARCHAR, fin_de_semana BOOLEAN, estacion VARCHAR);
CREATE TABLE dim_provincia(provincia_key INTEGER PRIMARY KEY, cod_provincia VARCHAR, provincia VARCHAR,
    cod_ccaa VARCHAR, ccaa VARCHAR, n_municipios INT);
CREATE TABLE dim_municipio(municipio_key INTEGER PRIMARY KEY, cod_ine VARCHAR UNIQUE, municipio VARCHAR,
    provincia_key INTEGER REFERENCES dim_provincia(provincia_key), homonimo BOOLEAN, en_demografia_ine BOOLEAN);
"""

# Tabla analítica: 1 fila por municipio con sus variables propias + las de su provincia (último dato disponible)
VISTA = """
CREATE TABLE analytic_municipio_features AS
WITH clima AS (   -- medias 2024-2025 por provincia
    SELECT provincia_key, AVG(temp_media) temp_media_c, AVG(temp_max) temp_max_c, AVG(hum_media) hum_media_pct,
           AVG(viento_medio) viento_medio_ms, SUM(dias_calor_extremo_estaciones)/NULLIF(SUM(n_estaciones),0)*12
               AS dias_calor_extremo_por_estacion_anio
    FROM fact_clima_provincia_mes WHERE tiempo_key >= 20240101 GROUP BY 1),
suelo AS (SELECT provincia_key, precio_eur_m2 FROM fact_suelo_provincia_anio WHERE tiempo_key = 20250101),
tel AS (SELECT * FROM fact_telecom_provincia_anio WHERE tiempo_key = 20250101),
dem_prov AS (SELECT provincia_key, SUM(demanda_provincia_mwh) AS demanda_provincia_2025_mwh
             FROM fact_demanda_provincia_dia WHERE tiempo_key BETWEEN 20250101 AND 20251231 GROUP BY 1),
cpd AS (SELECT provincia_key, COUNT(*) n_cpds_existentes FROM dim_cpd_existente GROUP BY 1),
dem AS (SELECT * FROM fact_demografia_municipio_anio WHERE tiempo_key = 20250101),
edu AS (SELECT cod_ine, pct_estudios_superiores FROM fact_demografia_municipio_anio
        WHERE tiempo_key = 20240101)
SELECT m.municipio_key, m.cod_ine, m.municipio, p.provincia, p.ccaa,
       dem.poblacion_total, dem.pct_mujeres, edu.pct_estudios_superiores,
       c.temp_media_c, c.temp_max_c, c.hum_media_pct, c.viento_medio_ms, c.dias_calor_extremo_por_estacion_anio,
       s.precio_eur_m2 AS precio_suelo_eur_m2, t.lineas_ftth, t.penetracion_ftth_pct,
       a.pct_llenado AS embalses_pct_llenado, a.anomalia_pct AS embalses_anomalia_pct,
       t.estaciones_5g, dp.demanda_provincia_2025_mwh,
       COALESCE(k.n_cpds_existentes, 0) AS n_cpds_existentes_provincia
FROM dim_municipio m
JOIN dim_provincia p USING (provincia_key)
LEFT JOIN dem ON dem.cod_ine = m.cod_ine
LEFT JOIN edu ON edu.cod_ine = m.cod_ine
LEFT JOIN clima c USING (provincia_key)
LEFT JOIN suelo s USING (provincia_key)
LEFT JOIN tel t USING (provincia_key)
LEFT JOIN fact_agua_provincia a USING (provincia_key)
LEFT JOIN cpd k USING (provincia_key)
LEFT JOIN dem_prov dp USING (provincia_key);
"""

# Tabla analítica por provincia (52 filas): evita que las variables provinciales se cuenten muchas veces
# (una por municipio) al calcular correlaciones. Base de la Fase 4 (EDA).
VISTA_PROVINCIA = """
CREATE TABLE analytic_provincia_features AS
WITH pob AS (SELECT m.provincia_key, SUM(d.poblacion_total) AS poblacion_2025, COUNT(*) AS n_municipios_con_dato
             FROM dim_municipio m JOIN fact_demografia_municipio_anio d ON d.cod_ine = m.cod_ine
             WHERE d.tiempo_key = 20250101 GROUP BY 1),
clima AS (SELECT provincia_key, AVG(temp_media) temp_media_c, AVG(temp_max) temp_max_c, AVG(hum_media) hum_media_pct,
                 AVG(viento_medio) viento_medio_ms,
                 SUM(dias_calor_extremo_estaciones) / NULLIF(SUM(n_estaciones), 0) * 12 AS dias_calor_extremo_por_estacion_anio
          FROM fact_clima_provincia_mes WHERE tiempo_key >= 20240101 GROUP BY 1),
suelo AS (SELECT provincia_key, precio_eur_m2 AS precio_suelo_eur_m2 FROM fact_suelo_provincia_anio WHERE tiempo_key = 20250101),
tel AS (SELECT provincia_key, lineas_ftth, penetracion_ftth_pct, estaciones_5g FROM fact_telecom_provincia_anio WHERE tiempo_key = 20250101),
dem AS (SELECT provincia_key, SUM(demanda_provincia_mwh) AS demanda_2025_mwh FROM fact_demanda_provincia_dia
        WHERE tiempo_key BETWEEN 20250101 AND 20251231 GROUP BY 1),
cpd AS (SELECT provincia_key, COUNT(*) AS n_cpds_existentes, SUM(redes_conectadas) AS redes_cpds FROM dim_cpd_existente
        WHERE provincia_key IS NOT NULL GROUP BY 1),
pop AS (SELECT provincia_key,
               MAX(poblacion) FILTER (WHERE tiempo_key = 20250101) / NULLIF(MAX(poblacion) FILTER (WHERE tiempo_key = 20210101), 0) * 100 - 100
                 AS crecimiento_poblacion_2021_2025_pct
        FROM fact_poblacion_provincia_trim WHERE sexo = 'Total' AND nacionalidad = 'Total' AND lugar_nacimiento = 'Total'
        GROUP BY 1),
paro AS (SELECT provincia_key,
                AVG(valor_pct) FILTER (WHERE indicador = 'tasa_paro') AS tasa_paro_pct_2025,
                AVG(valor_pct) FILTER (WHERE indicador = 'tasa_actividad') AS tasa_actividad_pct_2025
         FROM fact_paro_provincia_trim WHERE sexo = 'Ambos sexos' AND tiempo_key BETWEEN 20250101 AND 20251231 GROUP BY 1),
env AS (SELECT provincia_key, indice_envejecimiento AS indice_envejecimiento_2025
        FROM fact_envejecimiento_provincia_anio WHERE tiempo_key = 20250101),
est AS (SELECT provincia_key,
               SUM(personas_15mas) FILTER (WHERE nivel_estudios LIKE '%superior') / NULLIF(SUM(personas_15mas) FILTER (WHERE nivel_estudios = 'Total'), 0) * 100
                 AS pct_estudios_superiores_prov_2024
        FROM fact_estudios_provincia_anio WHERE tiempo_key = 20240101 AND sexo = 'Total' AND pais_nacimiento = 'Total' GROUP BY 1)
SELECT p.provincia_key, p.provincia, p.ccaa, pob.poblacion_2025, c.temp_media_c, c.temp_max_c, c.hum_media_pct,
       c.viento_medio_ms, c.dias_calor_extremo_por_estacion_anio, s.precio_suelo_eur_m2, t.lineas_ftth,
       t.penetracion_ftth_pct, t.estaciones_5g, a.pct_llenado AS embalses_pct_llenado,
       a.anomalia_pct AS embalses_anomalia_pct, d.demanda_2025_mwh,
       d.demanda_2025_mwh / NULLIF(pob.poblacion_2025, 0) AS demanda_mwh_por_habitante,
       t.lineas_ftth / NULLIF(pob.poblacion_2025, 0) * 1000 AS ftth_por_1000_hab,
       COALESCE(k.n_cpds_existentes, 0) AS n_cpds_existentes, COALESCE(k.redes_cpds, 0) AS redes_cpds,
       po.crecimiento_poblacion_2021_2025_pct, pa.tasa_paro_pct_2025, pa.tasa_actividad_pct_2025,
       e.indice_envejecimiento_2025, es.pct_estudios_superiores_prov_2024
FROM dim_provincia p
LEFT JOIN pob ON pob.provincia_key = p.provincia_key
LEFT JOIN clima c ON c.provincia_key = p.provincia_key
LEFT JOIN suelo s ON s.provincia_key = p.provincia_key
LEFT JOIN tel t ON t.provincia_key = p.provincia_key
LEFT JOIN fact_agua_provincia a ON a.provincia_key = p.provincia_key
LEFT JOIN dem d ON d.provincia_key = p.provincia_key
LEFT JOIN cpd k ON k.provincia_key = p.provincia_key
LEFT JOIN pop po ON po.provincia_key = p.provincia_key
LEFT JOIN paro pa ON pa.provincia_key = p.provincia_key
LEFT JOIN env e ON e.provincia_key = p.provincia_key
LEFT JOIN est es ON es.provincia_key = p.provincia_key;
"""


def main() -> None:
    WH.mkdir(parents=True, exist_ok=True)
    for sub in ("csv", "parquet"):
        (WH / sub).mkdir(exist_ok=True)
    db = WH / "cpd_dwh.duckdb"
    db.unlink(missing_ok=True)
    con = duckdb.connect(str(db))
    con.execute(DDL)

    enlace = leer("territorio/demografia_enlace_municipio.parquet")
    cpd = leer("telecomunicaciones/cpds_existentes.parquet")
    cpd["provincia_key"] = pd.to_numeric(cpd["provincia_cod"]).astype("Int64")   # 2 CPDs sin código postal válido
    cpd = cpd[["id", "name", "city", "latitude", "longitude", "net_count", "ix_count", "provincia_key"]]
    cpd.columns = ["cpd_id", "nombre", "ciudad", "latitud", "longitud", "redes_conectadas", "ixp_conectados", "provincia_key"]
    ixp = leer("telecomunicaciones/nodos_ixp.parquet").rename(columns={"id": "ixp_id", "name": "nombre", "city": "ciudad"})

    tablas = {"dim_tiempo": dim_tiempo(), "dim_provincia": dim_provincia(), "dim_municipio": dim_municipio(),
              "dim_cpd_existente": cpd, "dim_ixp": ixp}
    hechos = {"fact_energia_horaria": fact_energia_horaria,
              "fact_demanda_provincia_dia": fact_demanda_provincia_dia, "fact_clima_provincia_mes": fact_clima_provincia_mes,
              "fact_suelo_provincia_anio": fact_suelo_provincia_anio,
              "fact_telecom_provincia_anio": fact_telecom_provincia_anio, "fact_agua_provincia": fact_agua_provincia,
              "fact_demografia_municipio_anio": lambda: fact_demografia_municipio_anio(enlace),
              "fact_poblacion_provincia_trim": fact_poblacion_provincia_trim,
              "fact_paro_provincia_trim": fact_paro_provincia_trim,
              "fact_estudios_provincia_anio": fact_estudios_provincia_anio,
              "fact_envejecimiento_provincia_anio": fact_envejecimiento_provincia_anio}
    for nombre, df in tablas.items():
        cargar(con, nombre, df)
    for nombre, fn in hechos.items():
        print("==", nombre)
        cargar(con, nombre, fn())
    con.execute(VISTA)
    con.execute(VISTA_PROVINCIA)
    exportar(con.execute("SELECT * FROM analytic_provincia_features").df(), "analytic_provincia_features")
    df = con.execute("SELECT * FROM analytic_municipio_features").df()
    exportar(df, "analytic_municipio_features")
    print(f"analytic_municipio_features: {len(df):,} filas, {df.shape[1]} columnas")
    con.close()


def cargar(con, nombre: str, df: pd.DataFrame) -> None:
    """Crea (o rellena si existe por DDL) la tabla en DuckDB y exporta CSV + Parquet."""
    existe = con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [nombre]).fetchall()[0][0]
    con.register("tmp_df", df)
    if existe:
        con.execute(f"INSERT INTO {nombre} SELECT * FROM tmp_df")
    else:
        con.execute(f"CREATE TABLE {nombre} AS SELECT * FROM tmp_df")
    con.unregister("tmp_df")
    exportar(df, nombre)
    print(f"   {nombre}: {len(df):,} filas")


def exportar(df: pd.DataFrame, nombre: str) -> None:
    df.to_csv(WH / "csv" / f"{nombre}.csv", index=False, encoding="utf-8")
    df.to_parquet(WH / "parquet" / f"{nombre}.parquet", index=False, compression="snappy")


if __name__ == "__main__":
    main()
