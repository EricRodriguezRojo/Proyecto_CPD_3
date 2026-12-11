"""
ETL - Limpieza y transformación de los datasets brutos (Fase 2: Data Lake raw -> clean)

Entrada  : data/raw/<tema>/...            (descarga de la carpeta DatasetsBrutos de Drive)
Salida   : data/clean/csv/<tema>/*.csv    (legible, para Streamlit)
           data/clean/parquet/<tema>/*.parquet  (mismo contenido, comprimido)
           data/clean/informe_calidad.csv (filas in/out y nulos por dataset)

Temas: energia (demanda, eolica, solar, precio), clima, agua, demografia, suelo,
       telecomunicaciones.

Decisiones principales (se detallan en docs/Proyecto3-CPD.docx):
  * Todos los ficheros se leen en UTF-8 (con BOM) y se guardan en UTF-8.
  * Los outliers NO se borran, se marcan (un pico de demanda es información real).
  * Valores no numéricos ("n.s.", ".", "N/A") pasan a NaN, nunca a 0.
  * Los nombres de municipio/provincia se normalizan (strip) pero se conserva el original.

Ejecutar desde la raíz del proyecto:   python etl/limpieza_datasets.py [tema ...]
Requiere: pandas, pyarrow, xlrd
"""

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
INFORME: list[dict] = []          # métricas de calidad por dataset

TZ = "Europe/Madrid"
ESTACIONES = {12: "invierno", 1: "invierno", 2: "invierno", 3: "primavera", 4: "primavera",
              5: "primavera", 6: "verano", 7: "verano", 8: "verano", 9: "otoño",
              10: "otoño", 11: "otoño"}
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

# Código INE de provincia (2 primeros dígitos del código postal) -> nombre
PROVINCIAS = {
    "01": "Álava", "02": "Albacete", "03": "Alicante", "04": "Almería", "05": "Ávila", "06": "Badajoz",
    "07": "Baleares", "08": "Barcelona", "09": "Burgos", "10": "Cáceres", "11": "Cádiz", "12": "Castellón",
    "13": "Ciudad Real", "14": "Córdoba", "15": "A Coruña", "16": "Cuenca", "17": "Girona", "18": "Granada",
    "19": "Guadalajara", "20": "Gipuzkoa", "21": "Huelva", "22": "Huesca", "23": "Jaén", "24": "León",
    "25": "Lleida", "26": "La Rioja", "27": "Lugo", "28": "Madrid", "29": "Málaga", "30": "Murcia",
    "31": "Navarra", "32": "Ourense", "33": "Asturias", "34": "Palencia", "35": "Las Palmas",
    "36": "Pontevedra", "37": "Salamanca", "38": "Santa Cruz de Tenerife", "39": "Cantabria",
    "40": "Segovia", "41": "Sevilla", "42": "Soria", "43": "Tarragona", "44": "Teruel", "45": "Toledo",
    "46": "Valencia", "47": "Valladolid", "48": "Bizkaia", "49": "Zamora", "50": "Zaragoza",
    "51": "Ceuta", "52": "Melilla"}


# ----------------------------------------------------------------------------- utilidades
def guardar(df: pd.DataFrame, tema: str, nombre: str, bruto_filas: int | None = None) -> None:
    """Guarda el dataset limpio en CSV y Parquet (misma ruta por tema) y anota métricas de calidad."""
    for fmt in ("csv", "parquet"):
        (CLEAN / fmt / tema).mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN / "csv" / tema / f"{nombre}.csv", index=False, encoding="utf-8")
    df.to_parquet(CLEAN / "parquet" / tema / f"{nombre}.parquet", index=False, compression="snappy")
    INFORME.append({"tema": tema, "dataset": nombre, "filas_raw": bruto_filas, "filas_clean": len(df),
                    "columnas": df.shape[1], "nulos_total": int(df.isna().sum().sum()),
                    "pct_nulos": round(float(df.isna().mean().mean()) * 100, 2)})
    print(f"  [{tema}] {nombre}: {len(df):,} filas x {df.shape[1]} cols")


def leer_csv(ruta: Path, **kw) -> pd.DataFrame:
    """Lectura UTF-8 con BOM; los textos 'N/A' pasan a NaN."""
    return pd.read_csv(ruta, encoding="utf-8-sig", na_values=["N/A", "n.s.", "."], **kw)


def añadir_calendario(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Descompone una fecha en año, mes, día, día de la semana, fin de semana y estación (tip profe)."""
    f = df[col]
    df["anio"], df["mes"], df["dia"] = f.dt.year, f.dt.month, f.dt.day
    df["dia_semana"] = f.dt.dayofweek.map(dict(enumerate(DIAS)))
    df["fin_de_semana"] = f.dt.dayofweek >= 5
    df["estacion"] = f.dt.month.map(ESTACIONES)
    return df


# ----------------------------------------------------------------------------- ENERGIA
ENERGIA = {"demanda_electrica": "demanda_electrica_mw", "generacion_eolica": "generacion_eolica_mw",
           "generacion_solar": "generacion_solar_mw", "precio_energia": "precio_energia_eur_mwh"}


def etl_energia() -> None:
    """Red Eléctrica (ESIOS) horario 2020-2025.

    Pasos: unir años -> fecha a UTC (evita el problema del cambio de hora) -> quitar duplicados ->
    rejilla horaria completa -> interpolar huecos de <=3 h -> marcar outliers (IQR por mes y hora)
    -> variables temporales -> diferencia con el mismo día del año anterior (364 d, respeta
    laborable/finde) -> desviación respecto a la media mensual del año.
    """
    for carpeta, valor in ENERGIA.items():
        ficheros = sorted((RAW / "energia" / carpeta).glob("*.csv"))
        df = pd.concat((leer_csv(f) for f in ficheros), ignore_index=True)
        n_raw = len(df)
        df = df.rename(columns={"Valor": valor, "Fecha": "f", "Zona_Geografica": "zona"})
        df[valor] = pd.to_numeric(df[valor], errors="coerce")
        df["fecha_utc"] = pd.to_datetime(df["f"], utc=True, errors="coerce")
        df = df.dropna(subset=["fecha_utc"]).drop_duplicates(["zona", "fecha_utc"]).drop(columns="f")
        salida = []
        for zona, g in df.groupby("zona"):
            g = g.set_index("fecha_utc").sort_index()
            g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h", tz="UTC"))
            g["zona"] = zona
            g["dato_imputado"] = g[valor].isna()
            g[valor] = g[valor].interpolate(method="time", limit=3)      # solo huecos cortos
            g.index.name = "fecha_utc"
            salida.append(g.reset_index())
        df = pd.concat(salida, ignore_index=True)
        df["fecha_local"] = df["fecha_utc"].dt.tz_convert(TZ).dt.tz_localize(None)
        df["hora"] = df["fecha_local"].dt.hour
        df = añadir_calendario(df, "fecha_local")
        # outliers: fuera de 1.5*IQR dentro de su mes y hora -> marcados, no borrados
        grp = df.groupby(["zona", "mes", "hora"])[valor]
        q1, q3 = grp.transform(lambda s: s.quantile(.25)), grp.transform(lambda s: s.quantile(.75))
        df["outlier"] = (df[valor] < q1 - 1.5 * (q3 - q1)) | (df[valor] > q3 + 1.5 * (q3 - q1))
        # diferencia respecto al mismo día/hora del año anterior (364 días = mismo día de la semana)
        df = df.sort_values(["zona", "fecha_utc"])
        ant = df[["zona", "fecha_utc", valor]].copy()
        ant["fecha_utc"] += pd.Timedelta(days=364)
        df = df.merge(ant.rename(columns={valor: "valor_hace_364d"}), on=["zona", "fecha_utc"], how="left")
        df["dif_vs_364d"] = df[valor] - df["valor_hace_364d"]
        df["dif_vs_364d_pct"] = df["dif_vs_364d"] / df["valor_hace_364d"] * 100
        # desviación respecto a la media mensual del propio año
        media_mes = df.groupby(["zona", "anio", "mes"])[valor].transform("mean")
        df["media_mensual"] = media_mes
        df["desv_vs_media_mensual"] = df[valor] - media_mes
        guardar(df, "energia/" + carpeta, carpeta, n_raw)
        if carpeta == "demanda_electrica":
            demanda_provincial(df)


def demanda_provincial(df: pd.DataFrame) -> None:
    """Reparte la demanda peninsular por provincia con los coeficientes de consumo del equipo.

    Nota del equipo (Drive: 'Porcentaje de poblacion por comunidad'): cada provincia consume una fracción
    fija de la energía peninsular (ej. Madrid 15,78 %). Los coeficientes suman 1,0 (46 provincias).
    Resultado diario (MWh) para no multiplicar por 46 las 52.608 horas.
    """
    coef = pd.read_csv(RAW / "energia" / "coeficientes" / "coeficientes_consumo_provincial.csv")
    dia = (df[df["zona"] == "Península"].groupby(df["fecha_local"].dt.normalize())["demanda_electrica_mw"]
           .sum().rename("demanda_peninsula_mwh").reset_index().rename(columns={"fecha_local": "fecha"}))
    out = dia.merge(coef, how="cross")
    out["demanda_provincia_mwh"] = out["demanda_peninsula_mwh"] * out["coeficiente"]
    guardar(out, "energia/demanda_electrica", "demanda_provincial_diaria", len(df))


# ----------------------------------------------------------------------------- CLIMA
def etl_clima() -> None:
    """AEMET diario 2020-2025 por estación.

    Coma decimal -> float; se descartan columnas con >70 % de nulos (presión y sol) y las de hora;
    se añade calendario y un agregado provincia-mes con indicadores útiles para un CPD
    (temperatura media/máxima, días de calor extremo >=35 ºC, humedad, viento).
    """
    ficheros = sorted((RAW / "clima").glob("dataset_clima_*.csv"))
    df = pd.concat((pd.read_csv(f, encoding="utf-8-sig", dtype=str) for f in ficheros), ignore_index=True)
    n_raw = len(df)
    df = df.drop(columns=[c for c in df.columns if c.startswith("hora")])
    df = df.drop(columns=["presMax", "presMin", "sol"], errors="ignore")
    texto = ["fecha", "indicativo", "nombre", "provincia"]
    for c in df.columns.difference(texto):
        df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    df["provincia"] = df["provincia"].str.strip().str.upper()
    df["nombre"] = df["nombre"].str.strip()
    df = df.dropna(subset=["fecha"]).drop_duplicates(["fecha", "indicativo"])
    df = df.rename(columns={"tmed": "temp_media", "tmin": "temp_min", "tmax": "temp_max", "prec": "precip_mm",
                            "hrMedia": "hum_media", "hrMax": "hum_max", "hrMin": "hum_min",
                            "velmedia": "viento_medio", "racha": "racha_max", "dir": "dir_viento",
                            "pintMax": "precip_int_max", "altitud": "altitud_m"})
    df["calor_extremo"] = df["temp_max"] >= 35          # día de calor extremo
    df = añadir_calendario(df, "fecha")
    guardar(df, "clima", "clima_diario_estaciones", n_raw)

    agg = (df.groupby(["provincia", "anio", "mes"])
             .agg(temp_media=("temp_media", "mean"), temp_max=("temp_max", "mean"),
                  temp_max_abs=("temp_max", "max"), temp_min=("temp_min", "mean"),
                  hum_media=("hum_media", "mean"), viento_medio=("viento_medio", "mean"),
                  precip_suma_estaciones_mm=("precip_mm", "sum"), dias_calor_extremo_estaciones=("calor_extremo", "sum"),
                  n_estaciones=("indicativo", "nunique")).round(2).reset_index())
    guardar(agg, "clima", "clima_provincia_mensual", n_raw)


# ----------------------------------------------------------------------------- AGUA
def etl_agua() -> None:
    """Agua: INE (bienal por CCAA), embalses MITECO (foto semanal) y estado actual (con coordenadas)."""
    # INE: el prefijo de comunidad se coló en 'Indicador' ("Principado de, 1. Volumen...") -> se separa
    ine = leer_csv(RAW / "agua" / "dataset_agua_ine.csv")
    n_raw = len(ine)
    ine["Indicador"] = ine["Indicador"].str.strip()
    pref = ine["Indicador"].str.extract(r"^(.*?),\s*(\d.*)$")
    ine["sufijo_comunidad"] = pref[0]
    ine["Indicador"] = pref[1].fillna(ine["Indicador"])
    ine["Territorio"] = ine["Territorio"].str.strip()
    ine = ine.rename(columns={"Territorio": "territorio", "Indicador": "indicador", "Año": "anio", "Valor": "valor"})
    ine["valor"] = pd.to_numeric(ine["valor"], errors="coerce")
    ine = ine.drop_duplicates(["territorio", "indicador", "anio"])
    guardar(ine, "agua", "agua_ine_ccaa", n_raw)

    emb = pd.read_csv(RAW / "agua" / "embalses-ultima-semana.csv", sep=";", decimal=",", encoding="utf-8-sig")
    n_raw = len(emb)
    emb["fecha"] = pd.to_datetime(emb["fecha"], errors="coerce")
    for c in ("embalse", "cuenca", "comunidad", "provincia"):
        emb[c] = emb[c].str.strip()
    # anomalía de sequía: llenado actual frente a la media de los últimos 10 años
    emb["anomalia_pct"] = emb["porcentaje"] - emb["media_10_anios_porcentaje"]
    guardar(emb.drop_duplicates("id_miteco"), "agua", "embalses_semana", n_raw)

    est = pd.read_csv(RAW / "agua" / "estado-actual.csv", sep=";", encoding="utf-8-sig")
    n_raw = len(est)
    est["observed_at"] = pd.to_datetime(est["observed_at"], errors="coerce")
    guardar(est.drop_duplicates("id"), "agua", "embalses_estado_actual_coordenadas", n_raw)


# ----------------------------------------------------------------------------- DEMOGRAFIA
SEXOS = {"Total", "Hombres", "Mujeres"}
EDAD_RE = re.compile(r"^(Todas las edades|De \d+ a \d+ años|De \d+ y más años|\d+ y más años)$")
NACIONALIDAD = {"España", "Extranjero"}
GENERICOS = {"Total", "Dato base", "Personas", "Total habitantes"}


def marcar_homonimos(t: pd.DataFrame, claves: list) -> pd.DataFrame:
    """Municipios con el mismo nombre en distintas provincias (ej. Arroyomolinos) llegan como filas
    repetidas sin código INE. No se borran: `n_homonimo` numera cada aparición (orden del fichero)."""
    t["n_homonimo"] = t.groupby(claves).cumcount()
    return t


def _segmentos(serie: pd.Series) -> pd.DataFrame:
    """Divide la columna 'Municipio_Detalle' del INE en segmentos (separados por '. ')."""
    return serie.str.strip().str.rstrip(".").str.split(". ", regex=False, expand=True).apply(lambda c: c.str.strip())


def _primero(seg: pd.DataFrame, valido) -> pd.Series:
    """Primer segmento de cada fila que cumple `valido` (el orden de los campos cambia entre filas)."""
    out = pd.Series(pd.NA, index=seg.index, dtype="object")
    for c in seg.columns:
        m = out.isna() & seg[c].map(lambda x: isinstance(x, str) and valido(x))
        out[m] = seg.loc[m, c]
    return out


def _desglosar_ine(df: pd.DataFrame, municipio_primero: bool, campos: dict) -> pd.DataFrame:
    """Convierte 'Municipio_Detalle' en columnas tidy. `campos` = {columna: función-validadora}.

    En las tablas del INE el orden de las dimensiones cambia de una fila a otra; se identifica cada
    dimensión por su contenido, y 'Total' es el valor por defecto de cada dimensión.
    """
    seg = _segmentos(df["Municipio_Detalle"])
    out = pd.DataFrame(index=df.index)
    if municipio_primero:
        out["municipio"] = seg[0]
        resto = seg.drop(columns=0)
    else:  # Tasa_Envejecimiento: el municipio es el segmento que no es dimensión ni genérico
        conocido = lambda x: x in SEXOS or x in GENERICOS or EDAD_RE.match(x)
        out["municipio"] = _primero(seg, lambda x: not conocido(x))
        resto = seg
    for col, valido in campos.items():
        out[col] = _primero(resto, valido)
    return out


def etl_demografia() -> None:
    """INE (población, envejecimiento, nivel educativo, 'desempleo'): formato ancho-texto -> tidy.

    NOTA: los ficheros no traen el código INE del municipio, solo el nombre. La unión con el resto
    de fuentes por código de 5 dígitos queda como tarea pendiente (ver documentación).
    """
    b = RAW / "demografia"
    # --- población total
    d = leer_csv(b / "dataset_demografia_ine.csv")
    n = len(d)
    t = _desglosar_ine(d, True, {"sexo": lambda x: x in SEXOS and x != "Total"})
    t["sexo"] = t["sexo"].fillna("Total")
    t["anio"], t["poblacion"] = d["Año"], d["Valor"]
    guardar(marcar_homonimos(t, ["municipio", "sexo", "anio"]), "demografia", "poblacion_municipio", n)

    # --- envejecimiento (población por edad quinquenal y sexo)
    d = leer_csv(b / "Tasa_Envejecimiento_ine.csv")
    n = len(d)
    t = _desglosar_ine(d, False, {"sexo": lambda x: x in SEXOS and x != "Total", "grupo_edad": lambda x: bool(EDAD_RE.match(x))})
    t["sexo"] = t["sexo"].fillna("Total")
    t["anio"], t["poblacion"] = d["Año"], d["Valor"]
    t = marcar_homonimos(t, ["municipio", "sexo", "grupo_edad", "anio"])
    guardar(t, "demografia", "poblacion_por_edad", n)
    # indicador derivado: % de población de 65 o más años por municipio (sexo = Total)
    mayores = {"65 y más años", "De 65 a 69 años", "De 70 a 74 años", "De 75 a 79 años", "De 80 a 84 años",
               "De 85 a 89 años", "De 90 a 94 años", "De 95 a 99 años", "100 y más años"}
    tt = t[t["sexo"] == "Total"]
    tot = tt[tt["grupo_edad"] == "Todas las edades"].set_index("municipio")["poblacion"]
    may = tt[tt["grupo_edad"].isin(mayores)].groupby("municipio")["poblacion"].sum()
    env = pd.DataFrame({"poblacion_total": tot, "poblacion_65_mas": may}).dropna().reset_index()
    env["pct_mayores_65"] = (env["poblacion_65_mas"] / env["poblacion_total"] * 100).round(2)
    guardar(env, "demografia", "indice_envejecimiento", n)

    # --- nivel educativo (población 15+ por estudios, sexo y nacionalidad)
    d = leer_csv(b / "Nivel_Educativo_ine.csv")
    n = len(d)
    gen = lambda x: x in SEXOS or x in GENERICOS or x in NACIONALIDAD or x == "15 y más años"
    t = _desglosar_ine(d, True, {"sexo": lambda x: x in SEXOS and x != "Total",
                                 "nacionalidad": lambda x: x in NACIONALIDAD,
                                 "nivel_estudios": lambda x: not gen(x)})
    t["sexo"], t["nacionalidad"] = t["sexo"].fillna("Total"), t["nacionalidad"].fillna("Total")
    t["nivel_estudios"] = t["nivel_estudios"].fillna("Total")
    t["anio"], t["poblacion"] = d["Año"], d["Valor"]
    guardar(marcar_homonimos(t, ["municipio", "sexo", "nacionalidad", "nivel_estudios", "anio"]),
            "demografia", "nivel_educativo", n)

    # --- fichero 'Tasa_Desempleo': su contenido es población de 15+ por edad y estudios (no hay
    #     columna de parados); se limpia tal cual y se documenta la discrepancia
    d = leer_csv(b / "Tasa_Desempleo_ine.csv")
    n = len(d)
    gen = lambda x: x in SEXOS or x in GENERICOS or EDAD_RE.match(x)
    t = _desglosar_ine(d, True, {"sexo": lambda x: x in SEXOS and x != "Total",
                                 "grupo_edad": lambda x: bool(EDAD_RE.match(x)),
                                 "nivel_estudios": lambda x: not gen(x)})
    t["sexo"], t["nivel_estudios"] = t["sexo"].fillna("Total"), t["nivel_estudios"].fillna("Total")
    t["grupo_edad"] = t["grupo_edad"].fillna("Total")
    t["anio"], t["poblacion"] = d["Año"], d["Valor"]
    guardar(marcar_homonimos(t, ["municipio", "sexo", "grupo_edad", "nivel_estudios", "anio"]),
            "demografia", "poblacion_15mas_edad_estudios", n)
    etl_demografia_provincial()


# ----------------------------------------------------------------------------- DEMOGRAFÍA PROVINCIAL
NO_PENINSULARES = {"07", "35", "38", "51", "52"}      # Baleares, Las Palmas, Tenerife, Ceuta, Melilla
TRIMESTRE_POR_FECHA = {"1 de enero de": "T1", "1 de abril de": "T2", "1 de julio de": "T3", "1 de octubre de": "T4"}


def _territorio(nombres: pd.Series) -> pd.DataFrame:
    """Clasifica un nombre de territorio del INE: provincia (con código de 2 dígitos), total nacional o CCAA.

    Reutiliza la tabla de alias de territorio.py (Coruña, A / Rioja, La / Alicante/Alacant ...).
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from territorio import cod_provincia          # import tardío: territorio.py importa este módulo
    n = nombres.str.strip().str.rstrip(".").str.strip()
    cod = cod_provincia(n)
    ambito = np.where(n.eq("Total Nacional"), "nacional", np.where(cod.notna(), "provincia", "ccaa"))
    return pd.DataFrame({"territorio": n, "cod_provincia": cod,
                         "provincia": cod.map(PROVINCIAS), "ambito": ambito,
                         # la nota del equipo propone quedarse con las 47 peninsulares: se deja como marca
                         # (peninsular) en lugar de borrar islas y ciudades autónomas
                         "peninsular": cod.notna() & ~cod.isin(NO_PENINSULARES)})


def etl_demografia_provincial() -> None:
    """Cuatro ficheros INE por PROVINCIA (carpeta data/raw/demografia/provincial/): población 2020-2026,
    paro real (actividad/empleo/paro), nivel de estudios 2021-2024 y envejecimiento 2020-2026.

    Reglas de la nota del equipo (Drive, 'Nota de los datasets de demografia') aplicadas:
      * Municipio_Detalle se separa en columnas; el INE cambia el orden de sexo/provincia/nivel según la fila,
        así que cada trozo se clasifica por su CONTENIDO, no por su posición.
      * Nombres de provincia homogeneizados a código INE de 2 dígitos.
      * Duplicados exactos eliminados (Cantabria y La Rioja salían como CCAA y como provincia).
      * Las filas de Total Nacional y de CCAA se conservan pero marcadas en 'ambito' (no se mezclan con provincias).
      * Las 47 provincias peninsulares quedan marcadas en 'peninsular' (se pueden filtrar sin perder el resto).
    """
    b = RAW / "demografia" / "provincial"
    SEX = {"Total", "Hombres", "Mujeres"}
    sep = r"\.\s"

    # --- 1. población trimestral (sexo . provincia . nacionalidad . lugar nacimiento . Población . Número)
    d = leer_csv(b / "dataset_poblacion_provincias_ine.csv")
    n = len(d)
    s = d["Municipio_Detalle"].str.split(sep, regex=True, expand=True)
    t = _territorio(s[1])
    t["sexo"], t["nacionalidad"], t["lugar_nacimiento"] = s[0].str.strip(), s[2].str.strip(), s[3].str.strip()
    t["anio"] = d["Año"]
    # la columna Periodo trae 'T1' o la fecha en texto ('1 de enero de'): se unifica a trimestre
    t["trimestre"] = d["Periodo"].str.strip().replace(TRIMESTRE_POR_FECHA)
    t["fecha"] = pd.to_datetime(t["anio"].astype(str) + "-" + ((t["trimestre"].str[1].astype(int) - 1) * 3 + 1)
                                .astype(str).str.zfill(2) + "-01")
    t["poblacion"] = d["Valor"]
    t = t.drop_duplicates()
    guardar(t, "demografia", "poblacion_provincia_trimestral", n)

    # --- 2. paro: indicador . sexo/provincia (orden variable) . provincia/sexo . Total
    d = leer_csv(b / "dataset_tasa_paro_provincias_ine.csv")
    n = len(d)
    s = d["Municipio_Detalle"].str.split(sep, regex=True, expand=True)
    a, c = s[1].str.strip().str.rstrip("."), s[2].str.strip().str.rstrip(".")
    a_es_sexo = a.isin({"Ambos sexos", "Hombres", "Mujeres"})
    t = _territorio(c.where(a_es_sexo, a))
    t["sexo"] = a.where(a_es_sexo, c)
    t["indicador"] = s[0].str.strip().map(lambda x: "tasa_paro" if "paro" in x else
                                          ("tasa_empleo" if "empleo" in x else "tasa_actividad"))
    t["anio"], t["trimestre"], t["valor_pct"] = d["Año"], d["Periodo"].str.strip(), d["Valor"]
    t = t.drop_duplicates()
    guardar(t, "demografia", "paro_provincia_trimestral", n)

    # --- 3. nivel de estudios: territorio . edad . {sexo, nivel} . país nacimiento . {nivel, sexo} . Dato base
    d = leer_csv(b / "dataset_nivel_estudios_ine.csv")
    n = len(d)
    s = d["Municipio_Detalle"].str.split(sep, regex=True, expand=True)
    huecos = s[[1, 2, 4]].apply(lambda col: col.str.strip().str.rstrip("."))     # edad, sexo y nivel en orden variable
    es_sexo = huecos.isin(SEX)
    es_nivel = ~es_sexo & ~huecos.eq("15 y más años")
    # una columna es 'sexo' si vale Hombres/Mujeres; si vale 'Total' en las dos, da igual cuál sea cuál
    sexo = pd.Series("Total", index=d.index)
    nivel = pd.Series("Total", index=d.index)
    for col in (1, 2, 4):
        sexo = sexo.mask(huecos[col].isin({"Hombres", "Mujeres"}), huecos[col])
        nivel = nivel.mask(es_nivel[col], huecos[col])
    t = _territorio(s[0])
    t["sexo"], t["nivel_estudios"] = sexo, nivel
    t["pais_nacimiento"] = s[3].str.strip()
    t["anio"], t["personas_15mas"] = d["Año"], d["Valor"]
    t = t.drop_duplicates()
    guardar(t, "demografia", "nivel_estudios_provincia", n)

    # --- 4. envejecimiento (indicador . territorio)
    d = leer_csv(b / "dataset_envejecimiento_provincias_ine.csv")
    n = len(d)
    s = d["Municipio_Detalle"].str.split(sep, regex=True, expand=True)
    t = _territorio(s[1])
    t["anio"], t["indice_envejecimiento"] = d["Año"], d["Valor"]
    guardar(t.drop_duplicates(), "demografia", "envejecimiento_provincia", n)


# ----------------------------------------------------------------------------- SUELO
CCAA_MIVAU = {"Andalucía", "Aragón", "Asturias (Principado de )", "Balears (Illes)", "Canarias", "Cantabria",
              "Castilla y León", "Castilla-La Mancha", "Cataluña", "Comunitat Valenciana", "Extremadura",
              "Galicia", "Madrid (Comunidad de)", "Murcia (Región de)", "Navarra (Comunidad Foral de)",
              "País Vasco", "Rioja (La)", "Ceuta y Melilla"}


def etl_suelo() -> None:
    """MIVAU Tabla 4: precio del suelo urbano (€/m²) trimestral 2004-2026.

    Excel con cabecera de 3 filas (año / '(trimestre)' / trimestre) -> formato largo. Las provincias
    se distinguen de las CCAA con una lista cerrada de comunidades (los espacios finales no sirven). Se genera
    también la media anual por territorio (2021-2025) para cruzar con el resto de bloques.
    """
    x = pd.read_excel(RAW / "suelo" / "dataset_precio_suelo_mivau.xls", header=None, engine="xlrd")
    anios = x.iloc[10].ffill()
    trimestres = x.iloc[12]
    cols = [c for c in range(2, x.shape[1]) if isinstance(trimestres[c], str) and trimestres[c][0].isdigit()
            and str(anios[c]).startswith("Año")]
    filas = []
    for r in range(13, x.shape[0]):
        bruto = x.iat[r, 1]
        if not isinstance(bruto, str) or not bruto.strip():
            continue
        nivel = "nacional" if "TOTAL" in bruto else ("ccaa" if bruto.strip() in CCAA_MIVAU else "provincia")
        for c in cols:
            filas.append((bruto.strip(), nivel, int(re.search(r"\d{4}", anios[c]).group()),
                          int(trimestres[c][0]), x.iat[r, c]))
    df = pd.DataFrame(filas, columns=["territorio", "nivel", "anio", "trimestre", "precio_eur_m2"])
    df["precio_eur_m2"] = pd.to_numeric(df["precio_eur_m2"], errors="coerce")   # 'n.s.' y '.' -> NaN
    # comunidades uniprovinciales: son CCAA y provincia a la vez
    uni = ["Madrid (Comunidad de)", "Asturias (Principado de )", "Balears (Illes)", "Cantabria",
           "Murcia (Región de)", "Navarra (Comunidad Foral de)", "Rioja (La)"]
    df["uniprovincial"] = df["territorio"].isin([u.strip() for u in uni])
    n_raw = len(df)
    guardar(df, "suelo", "precio_suelo_trimestral", n_raw)
    anual = (df[df["anio"].between(2021, 2025)].groupby(["territorio", "nivel", "anio"], as_index=False)
               .agg(precio_eur_m2=("precio_eur_m2", "mean"), trimestres_validos=("precio_eur_m2", "count")))
    anual["precio_eur_m2"] = anual["precio_eur_m2"].round(2)
    guardar(anual, "suelo", "precio_suelo_anual_2021_2025", n_raw)


# ----------------------------------------------------------------------------- TELECOMUNICACIONES
def etl_telecom() -> None:
    """CNMC provincial (2007-2025), CPDs existentes y nodos IXP (PeeringDB)."""
    c = pd.read_csv(RAW / "telecomunicaciones" / "dataset_telecom_provincial_cnmc.csv", sep=";",
                    decimal=",", encoding="utf-8-sig", na_values=["N/A"])
    n = len(c)
    c.columns = ["anio", "provincia", "ccaa", "servicio", "concepto", "operador", "tecnologia_baf",
                 "tecnologia_acceso", "tipo_estacion_base", "tipo_ba_mayorista", "unidades",
                 "lineas_accesos", "estaciones_base", "penetracion_pct"]
    for col in c.select_dtypes(include=["object", "string"]).columns:
        c[col] = c[col].str.strip()
    guardar(c.drop_duplicates(), "telecomunicaciones", "telecom_provincial_cnmc", n)
    # tabla derivada: fibra (FTTH) por provincia y año, sumando operadores (2021+)
    f = c[(c["anio"] >= 2021) & (c["servicio"] == "Banda ancha fija") &
          (c["tecnologia_baf"] == "Líneas banda ancha FTTH")]
    ftth = f.groupby(["anio", "provincia"], as_index=False).agg(
        lineas_ftth=("lineas_accesos", "sum"), penetracion_ftth_pct=("penetracion_pct", "sum"),
        n_operadores=("operador", "nunique"))
    guardar(ftth, "telecomunicaciones", "fibra_ftth_provincial", n)
    # Notas del equipo: quedarse con estaciones base 5G y LTE (las 5G NSA/SA/DSS se agrupan en '5G')
    est = c[(c["anio"] >= 2021) & (c["servicio"] == "Estaciones Base")].copy()
    est["tipo_estacion_base"] = est["tipo_estacion_base"].str.replace("Estaciones base ", "", regex=False)
    est["tipo_estacion_base"] = est["tipo_estacion_base"].where(~est["tipo_estacion_base"].str.startswith("5G"), "5G")
    est = est[est["tipo_estacion_base"].isin(["5G", "LTE"])]
    est = est.groupby(["anio", "provincia", "tipo_estacion_base"], as_index=False)["estaciones_base"].sum()
    guardar(est, "telecomunicaciones", "estaciones_base_provincial", n)
    # Notas del equipo: 'Accesos instalados' (FTTH/FTTN y HFC desplegados) por provincia y año
    acc = c[(c["anio"] >= 2021) & (c["servicio"] == "Accesos instalados")]
    acc = acc.groupby(["anio", "provincia", "tecnologia_acceso"], as_index=False)["lineas_accesos"].sum()
    guardar(acc, "telecomunicaciones", "accesos_instalados_provincial", n)

    # CPDs: provincia a partir de los 2 primeros dígitos del código postal (state tiene 28 nulos)
    d = pd.read_csv(RAW / "telecomunicaciones" / "cpds_existentes_espana.csv", encoding="utf-8-sig", dtype={"zipcode": str})
    n = len(d)
    cp = d["zipcode"].fillna("").str.replace(r"\D", "", regex=True).str.zfill(5).str[:2]
    d["provincia_cod"] = cp.where(cp.isin(PROVINCIAS))
    d["provincia"] = d["provincia_cod"].map(PROVINCIAS)
    guardar(d, "telecomunicaciones", "cpds_existentes", n)
    # IXP: se elimina el correo técnico (dato de contacto sin uso analítico)
    i = pd.read_csv(RAW / "telecomunicaciones" / "nodos_ixp_espana.csv", encoding="utf-8-sig")
    guardar(i.drop(columns=["tech_email"], errors="ignore"), "telecomunicaciones", "nodos_ixp", len(i))


# ----------------------------------------------------------------------------- main
TEMAS = {"energia": etl_energia, "clima": etl_clima, "agua": etl_agua, "demografia": etl_demografia,
         "suelo": etl_suelo, "telecomunicaciones": etl_telecom}

if __name__ == "__main__":
    elegidos = sys.argv[1:] or list(TEMAS)
    for t in elegidos:
        print(f"== {t}")
        TEMAS[t]()
    if INFORME:
        out = CLEAN / "informe_calidad.csv"
        previo = pd.read_csv(out) if out.exists() else pd.DataFrame()
        nuevo = pd.DataFrame(INFORME)
        pd.concat([previo[~previo.get("dataset", pd.Series(dtype=str)).isin(nuevo["dataset"])], nuevo]).to_csv(out, index=False)
