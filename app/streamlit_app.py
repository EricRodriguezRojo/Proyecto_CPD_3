"""
Aplicación del Proyecto 3 (CPD) - Streamlit.

Al abrirla se ve SOLO el chat del asistente (barra lateral plegada). La barra lateral ofrece lo esencial (asistente, simulador y
dashboard de modelos) y, aparte, «Datos y análisis (equipo)» con el explorador de datos de las fases 1-4.

Qué hace : el explorador muestra, sección por sección (energía, clima, agua, demografía, suelo, telecomunicaciones),
           los datos limpios y el Data Warehouse, con una explicación en lenguaje llano de cada gráfico.
Idioma   : toda la web está en inglés y en español. El usuario elige en el conmutador English / Español (barra lateral y cabecera del chat);
           cada texto lleva sus dos versiones con `t(inglés, español)` (app/idioma_app.py). Por defecto, inglés.
Entrada  : data/clean/parquet/**  y  data/warehouse/{parquet,cpd_dwh.duckdb}
           (se generan con etl/limpieza_datasets.py, etl/territorio.py y etl/construir_dwh.py)
Ejecutar : streamlit run app/streamlit_app.py        (o doble clic en lanzar_app.bat)
"""
import sys
from functools import partial
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idioma_app as ia  # noqa: E402  (idioma de la web: inglés / español)
from chat_cpd import asistente  # noqa: E402  (Fase 5 · Paso 6: chat de recomendación)
from idioma_app import grafico, t  # noqa: E402
from simulador import es as num  # noqa: E402  (número con el formato del idioma activo)
from simulador_cpd import dashboard_modelos, simulador  # noqa: E402  (Fase 5 · Paso 6: simulador y dashboards)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean" / "parquet"
WH = ROOT / "data" / "warehouse"
MESES_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MESES_ES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
ESTACIONES = {"invierno": ("Winter", "Invierno"), "primavera": ("Spring", "Primavera"), "verano": ("Summer", "Verano"),
              "otoño": ("Autumn", "Otoño")}                  # los datos traen la estación en español
TEMAS_HALLAZGOS = {"Distribution": "Distribución", "Correlations": "Correlaciones", "Energy and climate": "Energía y clima",
                   "Existing data centers": "Centros de datos existentes", "Exploratory ranking": "Ranking exploratorio", "Quality": "Calidad"}

st.set_page_config(page_title="Data center assistant and simulator", page_icon="💬", layout="wide", initial_sidebar_state="collapsed")


# ----------------------------------------------------------------------------- utilidades
@st.cache_data(show_spinner=False)
def leer(ruta: str, columnas: tuple | None = None) -> pd.DataFrame:
    """Lee un Parquet (ruta relativa a data/) usando solo las columnas necesarias."""
    return pd.read_parquet(ROOT / "data" / ruta, columns=list(columnas) if columnas else None)


@st.cache_data(show_spinner=False)
def provincias() -> pd.DataFrame:
    return leer("warehouse/parquet/dim_provincia.parquet")


def meses() -> list[str]:
    return MESES_ES if ia.idioma() == "es" else MESES_EN


def explica(texto: str) -> None:
    """Caja azul con la explicación en lenguaje llano de lo que se está viendo."""
    st.info(t("📖 **What you're looking at:** ", "📖 **Qué estás viendo:** ") + texto)


def tabla_descarga(df: pd.DataFrame, nombre: str, alto: int = 350) -> None:
    """Muestra la tabla y un botón para bajarla en CSV."""
    st.dataframe(df, width="stretch", height=alto)
    st.download_button(t("⬇️ Download CSV", "⬇️ Descargar CSV"), df.to_csv(index=False).encode("utf-8"), f"{nombre}.csv", "text/csv",
                       key=f"dl_{nombre}")
    st.caption(t(f"{num(len(df), 0)} rows × {df.shape[1]} columns", f"{num(len(df), 0)} filas × {df.shape[1]} columnas"))


def metricas(items: list[tuple]) -> None:
    for col, (titulo, valor) in zip(st.columns(len(items)), items):
        col.metric(titulo, valor)


# ----------------------------------------------------------------------------- secciones
def inicio() -> None:
    st.title(t("🗄️ Data center viability platform", "🗄️ Plataforma de viabilidad de centros de datos"))
    st.write(t("Explorer for the data collected, cleaned and organized in **Phases 1-4**. "
               "Pick a section in the menu on the left. Every screen has a blue box "
               "that explains what you are looking at, and you can download any table as CSV.",
               "Explorador de los datos recogidos, limpiados y organizados en las **Fases 1-4**. "
               "Elige una sección en el menú de la izquierda. Cada pantalla tiene un recuadro azul "
               "que explica lo que estás viendo, y puedes descargar cualquier tabla en CSV."))
    inf = pd.read_csv(ROOT / "data" / "clean" / "informe_calidad.csv")
    metricas([(t("Clean tables", "Tablas limpias"), len(inf)), (t("Clean rows (total)", "Filas limpias (total)"), num(int(inf["filas_clean"].sum()), 0)),
              (t("Municipalities (INE master)", "Municipios (maestro del INE)"), num(8132, 0)), (t("Provinces", "Provincias"), 52)])
    st.subheader(t("Project phases", "Fases del proyecto"))
    st.table(pd.DataFrame({
        t("Phase", "Fase"): ["1", "2", "3", "4", "5", "6"],
        t("What it is", "En qué consiste"): [
            t("Dataset search", "Búsqueda de datasets"),
            t("Download, cleaning and transformation (CSV + Parquet)", "Descarga, limpieza y transformación (CSV + Parquet)"),
            t("Municipality master table and Data Warehouse", "Tabla maestra de municipios y Data Warehouse"),
            t("Exploratory analysis and correlations", "Análisis exploratorio y correlaciones"),
            t("Machine Learning models and time series", "Modelos de Machine Learning y series temporales"),
            t("Scenario simulator and dashboards", "Simulador de escenarios y paneles")],
        t("Status", "Estado"): [t("✅ Done", "✅ Hecha")] * 4 + [
            t("✅ Steps 1-6 done", "✅ Pasos 1-6 hechos"),
            t("🚧 Simulator, dashboards and assistant done (under review)", "🚧 Simulador, paneles y asistente hechos (en revisión)")]}))
    st.subheader(t("What data is there", "Qué datos hay"))
    st.table(pd.DataFrame({
        t("Section", "Sección"): [t("⚡ Energy", "⚡ Energía"), t("🌡️ Climate", "🌡️ Clima"), t("💧 Water", "💧 Agua"), t("👥 Demography", "👥 Demografía"),
                                  t("🏗️ Land", "🏗️ Suelo"), t("📡 Telecommunications", "📡 Telecomunicaciones")],
        t("Why it matters for a data center", "Por qué importa para un centro de datos"): [
            t("A data center uses a lot of electricity: we need to know demand, renewables and price.",
              "Un centro de datos consume mucha electricidad: necesitamos conocer la demanda, las renovables y el precio."),
            t("A cold climate makes cooling cheaper; extreme heat makes it more expensive.",
              "Un clima frío abarata la refrigeración; el calor extremo la encarece."),
            t("Cooling uses water: the state of the reservoirs and drought matter.",
              "La refrigeración gasta agua: importan el estado de los embalses y la sequía."),
            t("Population, education and aging: availability of staff and appeal of the area.",
              "Población, educación y envejecimiento: disponibilidad de personal y atractivo de la zona."),
            t("The price of land determines the initial investment.", "El precio del suelo determina la inversión inicial."),
            t("Fiber, 5G and internet exchange points (IXP) determine latency and connectivity.",
              "La fibra, el 5G y los puntos de intercambio de internet (IXP) determinan la latencia y la conectividad.")],
        t("Source", "Fuente"): ["Red Eléctrica (ESIOS)", "AEMET", "MITECO, INE", "INE", "MIVAU", "CNMC, PeeringDB"]}))


def energia() -> None:
    st.header(t("⚡ Energy", "⚡ Energía"))
    explica(t("Hourly data from Red Eléctrica (2020-2025): electricity demand, wind and solar generation (MW) and energy price "
              "(€/MWh). They tell us how much electricity there is and how much it costs.",
              "Datos horarios de Red Eléctrica (2020-2025): demanda eléctrica, generación eólica y solar (MW) y precio de la energía "
              "(€/MWh). Nos dicen cuánta electricidad hay y cuánto cuesta."))
    series = {t("Electricity demand (MW)", "Demanda eléctrica (MW)"): ("demanda_electrica", "demanda_electrica_mw"),
              t("Wind generation (MW)", "Generación eólica (MW)"): ("generacion_eolica", "generacion_eolica_mw"),
              t("Solar generation (MW)", "Generación solar (MW)"): ("generacion_solar", "generacion_solar_mw"),
              t("Energy price (€/MWh)", "Precio de la energía (€/MWh)"): ("precio_energia", "precio_energia_eur_mwh")}
    nombre = st.selectbox(t("Series", "Serie"), list(series))
    carpeta, col = series[nombre]
    df = leer(f"clean/parquet/energia/{carpeta}/{carpeta}.parquet")
    anios = st.slider(t("Years", "Años"), 2020, 2025, (2020, 2025))
    df = df[df["anio"].between(*anios)]
    t1, t2, t3, t4 = st.tabs([t("Evolution", "Evolución"), t("Hourly and seasonal pattern", "Patrón horario y estacional"),
                              t("Change vs previous year", "Cambio frente al año anterior"), t("Demand by province", "Demanda por provincia")])
    with t1:
        explica(t("Each point is the daily mean. It shows trends, seasonality (more demand in winter and summer) "
                  "and peaks.",
                  "Cada punto es la media diaria. Muestra tendencias, estacionalidad (más demanda en invierno y verano) "
                  "y picos."))
        d = df.set_index("fecha_local")[col].resample("D").mean().reset_index()
        grafico(px.line(d, x="fecha_local", y=col, labels={"fecha_local": t("Date", "Fecha"), col: nombre}))
        a = df.groupby("anio")[col].agg(["mean", "max", "min"]).round(1).reset_index()
        metricas([(t("Mean", "Media"), num(df[col].mean(), 1)), (t("Maximum", "Máximo"), num(df[col].max(), 1)),
                  (t("Minimum", "Mínimo"), num(df[col].min(), 1)), (t("Hours flagged as outliers", "Horas marcadas como atípicas"), int(df["outlier"].sum()))])
        st.dataframe(a.rename(columns={"anio": t("Year", "Año"), "mean": t("Mean", "Media"), "max": t("Max", "Máx."), "min": t("Min", "Mín.")}),
                     hide_index=True)
    with t2:
        explica(t("Heat map: mean by hour of the day (rows) and month (columns). Darker = higher value. "
                  "It shows, for example, at what hours demand is concentrated.",
                  "Mapa de calor: media por hora del día (filas) y mes (columnas). Más oscuro = valor más alto. "
                  "Muestra, por ejemplo, en qué horas se concentra la demanda."))
        h = df.pivot_table(index="hora", columns="mes", values=col, aggfunc="mean")
        h.columns = [meses()[m - 1] for m in h.columns]
        grafico(px.imshow(h, aspect="auto", color_continuous_scale="YlOrRd", origin="lower",
                          labels={"x": t("Month", "Mes"), "y": t("Hour", "Hora"), "color": nombre}))
        orden = ["invierno", "primavera", "verano", "otoño"]
        e = df.groupby("estacion")[col].mean().round(1).reindex(orden).rename(index={k: ESTACIONES[k][ia.idioma() == "es"] for k in orden})
        grafico(px.bar(e, labels={"value": nombre, "estacion": t("Season", "Estación")}))
    with t3:
        explica(t("Difference from the same weekday of the previous year (364 days earlier), in %. "
                  "Positive values = this year there is more than last year. The deviation from the "
                  "monthly mean is also computed (column desv_vs_media_mensual in the table).",
                  "Diferencia con el mismo día de la semana del año anterior (364 días antes), en %. "
                  "Valores positivos = este año hay más que el año pasado. También se calcula la desviación respecto "
                  "a la media mensual (columna desv_vs_media_mensual de la tabla)."))
        d = df.dropna(subset=["dif_vs_364d_pct"]).set_index("fecha_local")["dif_vs_364d_pct"].resample("ME").mean().reset_index()
        grafico(px.bar(d, x="fecha_local", y="dif_vs_364d_pct",
                       labels={"fecha_local": t("Month", "Mes"), "dif_vs_364d_pct": t("% vs previous year", "% frente al año anterior")}))
    with t4:
        explica(t("Peninsular demand is split among provinces using consumption coefficients (for example, Madrid "
                  "consumes 15.78%). These are estimated values, not measured by province.",
                  "La demanda peninsular se reparte entre las provincias con coeficientes de consumo (por ejemplo, Madrid "
                  "consume el 15,78 %). Son valores estimados, no medidos por provincia."))
        dp = leer("clean/parquet/energia/demanda_electrica/demanda_provincial_diaria.parquet")
        dp["anio"] = dp["fecha"].dt.year
        an = dp.groupby(["anio", "provincia"], as_index=False)["demanda_provincia_mwh"].sum()
        ay = st.selectbox(t("Year", "Año"), sorted(an["anio"].unique(), reverse=True))
        top = an[an["anio"] == ay].sort_values("demanda_provincia_mwh", ascending=False)
        grafico(px.bar(top, x="provincia", y="demanda_provincia_mwh", labels={"demanda_provincia_mwh": "MWh", "provincia": ""}))
    with st.expander(t("See data table", "Ver la tabla de datos")):
        tabla_descarga(df.drop(columns=["fecha_utc"]).head(5000), f"energia_{carpeta}")
        st.caption(t("Only the first 5,000 rows are shown; the full CSV is in data/clean/csv/energia/.",
                     "Solo se muestran las primeras 5.000 filas; el CSV completo está en data/clean/csv/energia/."))


def clima() -> None:
    st.header(t("🌡️ Climate", "🌡️ Clima"))
    explica(t("Daily data from AEMET (2020-2025) summarized by province and month. A cold, dry climate makes "
              "cooling a data center cheaper; extreme heat (≥ 35 °C) makes it more expensive.",
              "Datos diarios de AEMET (2020-2025) resumidos por provincia y mes. Un clima frío y seco abarata "
              "la refrigeración de un centro de datos; el calor extremo (≥ 35 °C) la encarece."))
    c = leer("warehouse/parquet/fact_clima_provincia_mes.parquet").merge(provincias(), on="provincia_key")
    c["anio"], c["mes"] = c["tiempo_key"] // 10000, (c["tiempo_key"] // 100) % 100
    t1, t2, t3 = st.tabs([t("Province ranking", "Ranking de provincias"), t("Monthly evolution", "Evolución mensual"), t("Extreme heat", "Calor extremo")])
    with t1:
        explica(t("Provinces sorted by mean temperature over the chosen period. The coldest (top) are "
                  "the most favorable for cooling.",
                  "Provincias ordenadas por temperatura media en el periodo elegido. Las más frías (arriba) son "
                  "las más favorables para la refrigeración."))
        ar = st.slider(t("Years", "Años"), 2020, 2025, (2024, 2025), key="cl_a")
        r = c[c["anio"].between(*ar)].groupby("provincia", as_index=False).agg(
            temp_media=("temp_media", "mean"), temp_max=("temp_max", "mean"), humedad=("hum_media", "mean"),
            viento=("viento_medio", "mean")).round(2).sort_values("temp_media")
        grafico(px.bar(r, x="temp_media", y="provincia", orientation="h", height=900,
                       labels={"temp_media": t("Mean temperature (°C)", "Temperatura media (°C)"), "provincia": ""}))
        tabla_descarga(r, "clima_ranking_provincias")
    with t2:
        explica(t("Mean, maximum and minimum temperature of each month in the provinces you choose.",
                  "Temperatura media, máxima y mínima de cada mes en las provincias que elijas."))
        sel = st.multiselect(t("Provinces", "Provincias"), sorted(c["provincia"].unique()), default=["Madrid", "Soria", "Sevilla"])
        d = c[c["provincia"].isin(sel)].copy()
        d["fecha"] = pd.to_datetime(dict(year=d["anio"], month=d["mes"], day=1))
        etiq_var = {"temp_media": t("Mean temperature (°C)", "Temperatura media (°C)"), "temp_max": t("Max temperature (°C)", "Temperatura máxima (°C)"),
                    "temp_min": t("Min temperature (°C)", "Temperatura mínima (°C)"), "hum_media": t("Mean humidity (%)", "Humedad media (%)"),
                    "viento_medio": t("Mean wind (m/s)", "Viento medio (m/s)")}
        var = st.selectbox(t("Variable", "Variable"), list(etiq_var), format_func=lambda k: etiq_var[k])
        grafico(px.line(d.sort_values("fecha"), x="fecha", y=var, color="provincia",
                        labels={"fecha": t("Date", "Fecha"), var: etiq_var[var], "provincia": t("Province", "Provincia")}))
    with t3:
        explica(t("Number of extreme-heat days (≥ 35 °C) added up across all the province's stations, divided "
                  "by the number of stations: it is an intensity index, not an exact count of days.",
                  "Número de días de calor extremo (≥ 35 °C) sumados en todas las estaciones de la provincia y divididos "
                  "entre el número de estaciones: es un índice de intensidad, no un recuento exacto de días."))
        e = c.groupby(["provincia", "anio"], as_index=False).agg(d=("dias_calor_extremo_estaciones", "sum"),
                                                                  n=("n_estaciones", "sum"))
        e["dias_por_estacion_y_anio"] = (e["d"] / e["n"] * 12).round(1)
        ay = st.selectbox(t("Year", "Año"), sorted(e["anio"].unique(), reverse=True), key="cl_ext")
        x = e[e["anio"] == ay].sort_values("dias_por_estacion_y_anio", ascending=False).head(20)
        grafico(px.bar(x, x="provincia", y="dias_por_estacion_y_anio",
                       labels={"provincia": t("Province", "Provincia"),
                               "dias_por_estacion_y_anio": t("Extreme-heat days per station and year", "Días de calor extremo por estación y año")}))


def agua() -> None:
    st.header(t("💧 Water", "💧 Agua"))
    explica(t("A data center with evaporative cooling uses a lot of water. Here you can see the state of the reservoirs "
              "(MITECO) and the INE water indicators by autonomous community.",
              "Un centro de datos con refrigeración evaporativa gasta mucha agua. Aquí ves el estado de los embalses "
              "(MITECO) y los indicadores de agua del INE por comunidad autónoma."))
    t1, t2, t3 = st.tabs([t("Reservoir map", "Mapa de embalses"), t("By province and drought", "Por provincia y sequía"), t("INE indicators", "Indicadores del INE")])
    with t1:
        explica(t("Each circle is a reservoir; the color shows its fill % (red = low) and the size its capacity.",
                  "Cada círculo es un embalse; el color indica su % de llenado (rojo = bajo) y el tamaño, su capacidad."))
        e = leer("clean/parquet/agua/embalses_estado_actual_coordenadas.parquet").dropna(subset=["latitude", "longitude"]).assign(capacity_hm3=lambda x: x["capacity_hm3"].fillna(1))
        f = px.scatter_map(e, lat="latitude", lon="longitude", color="fill_percentage", size="capacity_hm3",
                           hover_name="name", hover_data=["province", "basin", "volume_hm3"], zoom=4.8,
                           color_continuous_scale="RdYlBu", range_color=(0, 100), height=600,
                           labels={"fill_percentage": t("Fill (%)", "Llenado (%)"), "capacity_hm3": t("Capacity (hm³)", "Capacidad (hm³)"),
                                   "volume_hm3": t("Volume (hm³)", "Volumen (hm³)"), "province": t("Province", "Provincia"),
                                   "basin": t("Basin", "Cuenca")})
        grafico(f)
    with t2:
        explica(t("Current fill of each province's reservoirs compared with their 10-year average. "
                  "Positive anomaly = more water than usual; negative = drought risk.",
                  "Llenado actual de los embalses de cada provincia comparado con su media de 10 años. "
                  "Anomalía positiva = más agua de lo habitual; negativa = riesgo de sequía."))
        a = leer("warehouse/parquet/fact_agua_provincia.parquet").merge(provincias(), on="provincia_key")
        a = a.sort_values("anomalia_pct")
        grafico(px.bar(a, x="provincia", y="anomalia_pct", color="anomalia_pct", color_continuous_scale="RdYlGn",
                       labels={"anomalia_pct": t("Anomaly (% points)", "Anomalía (puntos porcentuales)"), "provincia": t("Province", "Provincia")}))
        tabla_descarga(a[["provincia", "n_embalses", "capacidad_hm3", "volumen_hm3", "pct_llenado", "media10_pct",
                          "anomalia_pct"]], "agua_provincias")
    with t3:
        explica(t("Biennial indicators (2018-2024) from INE on water: available volume, supplied volume, losses...",
                  "Indicadores bienales (2018-2024) del INE sobre el agua: volumen disponible, volumen suministrado, pérdidas..."))
        i = leer("clean/parquet/agua/agua_ine_ccaa.parquet")
        ind = st.selectbox(t("Indicator", "Indicador"), sorted(i["indicador"].unique()))
        d = i[(i["indicador"] == ind) & (i["territorio"] != "España")].dropna(subset=["valor"])
        grafico(px.line(d, x="anio", y="valor", color="territorio", markers=True,
                        labels={"anio": t("Year", "Año"), "valor": t("Value", "Valor"), "territorio": t("Territory", "Territorio")}))


def demografia() -> None:
    st.header(t("👥 Demography", "👥 Demografía"))
    explica(t("INE data by municipality: population, education and aging. They show the availability of "
              "skilled staff and the size of the surroundings.",
              "Datos del INE por municipio: población, educación y envejecimiento. Muestran la disponibilidad de "
              "personal cualificado y el tamaño del entorno."))
    t1, t2, t3, t4 = st.tabs([t("Population", "Población"), t("Education level", "Nivel educativo"), t("Aging", "Envejecimiento"),
                              t("Provinces (unemployment, education, series)", "Provincias (paro, educación, series)")])
    with t1:
        explica(t("Population by municipality and sex. Search for a municipality or look at the largest ones.",
                  "Población por municipio y sexo. Busca un municipio o mira los más grandes."))
        p = leer("clean/parquet/demografia/poblacion_municipio.parquet")
        p = p[p["sexo"] == "Total"]
        an = st.selectbox(t("Year", "Año"), sorted(p["anio"].unique(), reverse=True))
        p = p[p["anio"] == an]
        n = st.slider(t("Number of municipalities to show", "Número de municipios que mostrar"), 5, 50, 15)
        top = p.sort_values("poblacion", ascending=False).head(n)
        grafico(px.bar(top, x="poblacion", y="municipio", orientation="h", height=max(350, n * 25),
                       labels={"poblacion": t("Population", "Población"), "municipio": t("Municipality", "Municipio")}))
        b = st.text_input(t("Search municipality (name)", "Buscar municipio (nombre)"))
        if b:
            tabla_descarga(p[p["municipio"].str.contains(b, case=False, na=False)], "poblacion_busqueda")
        st.caption(t("Note: some names are repeated in several provinces (column n_homonimo).",
                     "Nota: algunos nombres se repiten en varias provincias (columna n_homonimo)."))
    with t2:
        explica(t("% of the population aged 15 or over with higher education (advanced vocational training, bachelor's, master's, "
                  "doctorate). Only available for about 4,100 municipalities, mostly the large ones.",
                  "% de la población de 15 años o más con estudios superiores (FP superior, grado, máster, "
                  "doctorado). Solo disponible para unos 4.100 municipios, sobre todo los grandes."))
        a = leer("warehouse/parquet/analytic_municipio_features.parquet",
                 ("municipio", "provincia", "poblacion_total", "pct_estudios_superiores")).dropna(subset=["pct_estudios_superiores"])
        grafico(px.histogram(a, x="pct_estudios_superiores", nbins=40,
                             labels={"pct_estudios_superiores": t("% with higher education", "% con estudios superiores")}))
        tabla_descarga(a.sort_values("pct_estudios_superiores", ascending=False).head(200), "estudios_superiores_top")
    with t3:
        explica(t("Percentage of the population aged 65 or over. This file only covers the 267 municipalities of the "
                  "province of Valencia (a limitation of the source).",
                  "Porcentaje de la población de 65 años o más. Este fichero solo cubre los 267 municipios de la "
                  "provincia de Valencia (una limitación de la fuente)."))
        e = leer("clean/parquet/demografia/indice_envejecimiento.parquet")
        grafico(px.scatter(e, x="poblacion_total", y="pct_mayores_65", hover_name="municipio", log_x=True,
                           labels={"poblacion_total": t("Total population", "Población total"), "pct_mayores_65": t("% aged 65+", "% de 65 años o más")}))
        tabla_descarga(e.sort_values("pct_mayores_65", ascending=False), "envejecimiento")
    with t4:
        explica(t("INE data by **province** over several years: quarterly population 2020-2026, actual unemployment, education level "
                  "2021-2024 and aging 2020-2026. They partly solve the lack of history in the municipal data.",
                  "Datos del INE por **provincia** a lo largo de varios años: población trimestral 2020-2026, paro real, nivel educativo "
                  "2021-2024 y envejecimiento 2020-2026. Resuelven en parte la falta de histórico de los datos municipales."))
        prov = leer("warehouse/parquet/analytic_provincia_features.parquet")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader(t("Unemployment rate 2025 (%)", "Tasa de paro 2025 (%)"))
            grafico(px.bar(prov.sort_values("tasa_paro_pct_2025").dropna(subset=["tasa_paro_pct_2025"]),
                           x="tasa_paro_pct_2025", y="provincia", orientation="h", height=900,
                           labels={"tasa_paro_pct_2025": t("Unemployment rate (%)", "Tasa de paro (%)")}).update_layout(yaxis_title=None))
        with c2:
            st.subheader(t("Aging index 2025", "Índice de envejecimiento 2025"))
            grafico(px.bar(prov.sort_values("indice_envejecimiento_2025").dropna(subset=["indice_envejecimiento_2025"]),
                           x="indice_envejecimiento_2025", y="provincia", orientation="h", height=900,
                           labels={"indice_envejecimiento_2025": t("Aging index", "Índice de envejecimiento")}).update_layout(yaxis_title=None))
        st.caption(t("Unemployment: mean of the four quarters of 2025 (both sexes). Aging: INE indicator of the structure "
                     "of the population (higher values = more elderly people per young person).",
                     "Paro: media de los cuatro trimestres de 2025 (ambos sexos). Envejecimiento: indicador del INE sobre la estructura "
                     "de la población (valores más altos = más personas mayores por cada joven)."))
        st.subheader(t("Evolution over time", "Evolución en el tiempo"))
        nombre = st.selectbox(t("Province", "Provincia"), sorted(prov["provincia"]), index=sorted(prov["provincia"]).index("Madrid"))
        cod = str(int(prov.loc[prov["provincia"] == nombre, "provincia_key"].iloc[0])).zfill(2)
        pob = leer("clean/parquet/demografia/poblacion_provincia_trimestral.parquet")
        pob = pob[(pob["cod_provincia"] == cod) & (pob["sexo"] == "Total") & (pob["nacionalidad"] == "Total")
                  & (pob["lugar_nacimiento"] == "Total")]
        paro = leer("clean/parquet/demografia/paro_provincia_trimestral.parquet")
        paro = paro[(paro["cod_provincia"] == cod) & (paro["sexo"] == "Ambos sexos")]
        paro = paro.assign(periodo=paro["anio"].astype(str) + " " + paro["trimestre"])
        g1, g2 = st.columns(2)
        with g1:
            grafico(px.line(pob.sort_values("fecha"), x="fecha", y="poblacion", markers=True,
                            title=t(f"Population of {nombre}", f"Población de {nombre}"),
                            labels={"fecha": t("Date", "Fecha"), "poblacion": t("Population", "Población")}))
        with g2:
            grafico(px.line(paro.sort_values(["anio", "trimestre"]), x="periodo", y="valor_pct", color="indicador",
                            title=t(f"Activity, employment and unemployment in {nombre} (%)", f"Actividad, empleo y paro en {nombre} (%)"),
                            labels={"periodo": t("Period", "Periodo"), "valor_pct": "%", "indicador": t("Indicator", "Indicador")}))
        tabla_descarga(prov[["provincia", "poblacion_2025", "crecimiento_poblacion_2021_2025_pct", "tasa_paro_pct_2025",
                             "tasa_actividad_pct_2025", "indice_envejecimiento_2025", "pct_estudios_superiores_prov_2024"]],
                       "demografia_provincial")
        st.caption(t("Note: Baleares, Canarias, Ceuta and Melilla are included; the 'peninsular' column of the clean tables "
                     "lets you keep only the 47 peninsular provinces, as the team note suggests.",
                     "Nota: se incluyen Baleares, Canarias, Ceuta y Melilla; la columna 'peninsular' de las tablas limpias "
                     "permite quedarse solo con las 47 provincias peninsulares, como sugiere la nota del equipo."))


def suelo() -> None:
    st.header(t("🏗️ Land price", "🏗️ Precio del suelo"))
    explica(t("Mean price of urban land in €/m² (Ministry of Housing). Cheaper land lowers the "
              "initial investment of the data center.",
              "Precio medio del suelo urbano en €/m² (Ministerio de Vivienda). El suelo más barato reduce la "
              "inversión inicial del centro de datos."))
    tab = leer("clean/parquet/suelo/precio_suelo_trimestral.parquet")
    tab["periodo"] = tab["anio"].astype(str) + " T" + tab["trimestre"].astype(str)
    t1, t2 = st.tabs([t("Ranking 2025", "Ranking 2025"), t("Evolution", "Evolución")])
    with t1:
        a = leer("clean/parquet/suelo/precio_suelo_anual_2021_2025.parquet")
        a = a[a["anio"] == a["anio"].max()].sort_values("precio_eur_m2")
        grafico(px.bar(a, x="precio_eur_m2", y="territorio", color="nivel", orientation="h", height=1100,
                       labels={"precio_eur_m2": "€/m²", "territorio": "", "nivel": t("Level", "Nivel")}))
        st.caption(t("The 'nivel' column tells apart province, autonomous community and national total.",
                     "La columna 'nivel' distingue entre provincia, comunidad autónoma y total nacional."))
    with t2:
        explica(t("Quarterly evolution since 2004. The effect of the 2008 crisis is visible.",
                  "Evolución trimestral desde 2004. Se aprecia el efecto de la crisis de 2008."))
        sel = st.multiselect(t("Territories", "Territorios"), sorted(tab["territorio"].unique()), default=["TOTAL NACIONAL", "Madrid (Comunidad de)"])
        d = tab[tab["territorio"].isin(sel)].copy()
        d["fecha"] = pd.PeriodIndex(d["anio"].astype(str) + "Q" + d["trimestre"].astype(str), freq="Q").to_timestamp()
        grafico(px.line(d.sort_values("fecha"), x="fecha", y="precio_eur_m2", color="territorio",
                        labels={"fecha": t("Date", "Fecha"), "precio_eur_m2": "€/m²", "territorio": t("Territory", "Territorio")}))


def telecom() -> None:
    st.header(t("📡 Telecommunications", "📡 Telecomunicaciones"))
    explica(t("A data center needs fiber, good mobile coverage and proximity to internet exchange points (IXP). "
              "CNMC data by province and PeeringDB data (existing data centers and IXPs).",
              "Un centro de datos necesita fibra, buena cobertura móvil y cercanía a los puntos de intercambio de internet (IXP). "
              "Datos de la CNMC por provincia y de PeeringDB (centros de datos e IXP existentes)."))
    t1, t2, t3 = st.tabs([t("Fiber and 5G", "Fibra y 5G"), t("Existing data centers", "Centros de datos existentes"),
                          t("Internet exchange points (IXP)", "Puntos de intercambio de internet (IXP)")])
    with t1:
        f = leer("warehouse/parquet/fact_telecom_provincia_anio.parquet").merge(provincias(), on="provincia_key")
        f["anio"] = f["tiempo_key"] // 10000
        ay = st.selectbox(t("Year", "Año"), sorted(f["anio"].unique(), reverse=True))
        etiq_ind = {"lineas_ftth": t("FTTH lines", "Líneas FTTH"), "penetracion_ftth_pct": t("FTTH penetration (%)", "Penetración FTTH (%)"),
                    "estaciones_5g": t("5G stations", "Estaciones 5G"), "estaciones_lte": t("LTE stations", "Estaciones LTE"),
                    "accesos_ftth_y_fttn": t("FTTH and FTTN accesses", "Accesos FTTH y FTTN")}
        var = st.selectbox(t("Indicator", "Indicador"), list(etiq_ind), format_func=lambda k: etiq_ind[k])
        explica(t("Fiber lines (FTTH), % penetration, 5G/LTE base stations and installed accesses by province.",
                  "Líneas de fibra (FTTH), % de penetración, estaciones base 5G/LTE y accesos instalados por provincia."))
        d = f[f["anio"] == ay].sort_values(var, ascending=False)
        grafico(px.bar(d, x="provincia", y=var, labels={"provincia": t("Province", "Provincia"), var: etiq_ind[var]}))
        tabla_descarga(d[["provincia", "anio", "lineas_ftth", "penetracion_ftth_pct", "n_operadores", "estaciones_5g",
                          "estaciones_lte", "accesos_ftth_y_fttn"]], "telecom_provincias")
    with t2:
        explica(t("72 interconnected data centers in Spain (competition and ecosystem). The size shows the number of "
                  "connected networks.",
                  "72 centros de datos interconectados en España (competencia y ecosistema). El tamaño indica el número de "
                  "redes conectadas."))
        c = leer("clean/parquet/telecomunicaciones/cpds_existentes.parquet")
        grafico(px.scatter_map(c, lat="latitude", lon="longitude", size="net_count", color="ix_count",
                               hover_name="name", hover_data=["city", "provincia"], zoom=4.8, height=550,
                               labels={"net_count": t("Networks", "Redes"), "ix_count": t("Exchange points", "Puntos de intercambio"),
                                       "city": t("City", "Ciudad"), "provincia": t("Province", "Provincia")}))
        n = c.groupby("provincia", as_index=False).size().sort_values("size", ascending=False)
        grafico(px.bar(n, x="provincia", y="size", labels={"size": t("No. of data centers", "N.º de centros de datos"), "provincia": t("Province", "Provincia")}))
    with t3:
        explica(t("The 18 neutral internet exchange points in Spain (Madrid, Barcelona, Valencia...). The closer a "
                  "data center is to one, the lower the latency. We do not compute distances yet: municipality coordinates are missing.",
                  "Los 18 puntos de intercambio de internet neutros de España (Madrid, Barcelona, Valencia...). Cuanto más cerca "
                  "esté un centro de datos de uno, menor es la latencia. Aún no calculamos distancias: faltan las coordenadas de los municipios."))
        tabla_descarga(leer("clean/parquet/telecomunicaciones/nodos_ixp.parquet"), "nodos_ixp")


def municipios() -> None:
    st.header(t("🗺️ Municipality explorer", "🗺️ Explorador de municipios"))
    explica(t("One row per municipality with all the indicators joined (analytical table of the Data Warehouse). "
              "Climate, land, fiber and water data belong to the municipality's **province** (the sources do not "
              "go into more detail). Filter, sort and compare.",
              "Una fila por municipio con todos los indicadores unidos (tabla analítica del Data Warehouse). "
              "Los datos de clima, suelo, fibra y agua son de la **provincia** del municipio (las fuentes no "
              "llegan a más detalle). Filtra, ordena y compara."))
    a = leer("warehouse/parquet/analytic_municipio_features.parquet")
    c1, c2 = st.columns(2)
    provs = c1.multiselect(t("Province", "Provincia"), sorted(a["provincia"].unique()))
    pmin = c2.number_input(t("Minimum population", "Población mínima"), 0, 4_000_000, 0, step=1000)
    d = a[(a["poblacion_total"].fillna(0) >= pmin)]
    if provs:
        d = d[d["provincia"].isin(provs)]
    t1, t2, t3, t4 = st.tabs([t("Table", "Tabla"), t("Compare two variables", "Comparar dos variables"), t("Correlations", "Correlaciones"),
                              t("Municipality profile", "Ficha del municipio")])
    with t1:
        tabla_descarga(d.sort_values("poblacion_total", ascending=False), "municipios_filtrados", 500)
    num_cols = [c for c in a.columns if a[c].dtype.kind in "fi" and c != "municipio_key"]
    with t2:
        explica(t("Each point is a municipality. Choose which variable goes on each axis to see relationships (for example, "
                  "temperature versus land price).",
                  "Cada punto es un municipio. Elige qué variable va en cada eje para ver relaciones (por ejemplo, "
                  "temperatura frente a precio del suelo)."))
        x = st.selectbox(t("X axis", "Eje X"), num_cols, index=num_cols.index("temp_media_c"))
        y = st.selectbox(t("Y axis", "Eje Y"), num_cols, index=num_cols.index("precio_suelo_eur_m2"))
        grafico(px.scatter(d.assign(poblacion_total=d["poblacion_total"].fillna(1)), x=x, y=y, color="provincia", hover_name="municipio",
                           size="poblacion_total", size_max=30,
                           labels={"provincia": t("Province", "Provincia"), "poblacion_total": t("Population", "Población")}))
    with t3:
        explica(t("How much the variables resemble each other (1 = they rise together, -1 = one rises and the other falls, 0 = no "
                  "relationship). It is a first look; the full analysis comes in Phase 4. Since several variables belong "
                  "to the province, the values repeat across municipalities of the same province.",
                  "Cuánto se parecen las variables entre sí (1 = suben juntas, -1 = una sube y la otra baja, 0 = sin "
                  "relación). Es un primer vistazo; el análisis completo llega en la Fase 4. Como varias variables son "
                  "de la provincia, los valores se repiten entre los municipios de la misma provincia."))
        corr = d[num_cols].corr().round(2)
        grafico(px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1, text_auto=True, aspect="auto", height=650))
    with t4:
        nombre = st.selectbox(t("Municipality", "Municipio"), sorted(a["municipio"].unique()),
                              index=sorted(a["municipio"].unique()).index("Zaragoza"))
        fila = a[a["municipio"] == nombre]
        if len(fila) > 1:
            st.warning(t("Several municipalities share this name; all of them are shown.",
                         "Varios municipios comparten este nombre; se muestran todos."))
        na = t("n/a", "n/d")
        for _, r in fila.iterrows():
            st.subheader(t(f"{r['municipio']} ({r['provincia']}) - INE code {r['cod_ine']}", f"{r['municipio']} ({r['provincia']}) - código INE {r['cod_ine']}"))
            metricas([(t("Population", "Población"), num(r["poblacion_total"], 0) if pd.notna(r["poblacion_total"]) else na),
                      (t("Mean temp. °C", "Temp. media °C"), num(r["temp_media_c"], 1)),
                      (t("Land €/m² (prov.)", "Suelo €/m² (prov.)"), num(r["precio_suelo_eur_m2"], 0) if pd.notna(r["precio_suelo_eur_m2"]) else na),
                      (t("FTTH lines (prov.)", "Líneas FTTH (prov.)"), num(r["lineas_ftth"], 0))])
            st.dataframe(r.to_frame(t("value", "valor")).astype(str), width="stretch")


def analisis() -> None:
    st.header(t("🔬 Exploratory analysis (Phase 4)", "🔬 Análisis exploratorio (Fase 4)"))
    explica(t("**EDA** (exploratory data analysis) means looking at the data calmly before modeling: seeing how it is distributed, "
              "which variables resemble each other and whether there are surprises. **Careful:** two variables moving together (correlation) "
              "does not mean one causes the other. Correlations are computed by **province (52)**, not by municipality, "
              "because climate, land, fiber and water only exist at that level and counting them 8,000 times would distort the results.",
              "**EDA** (análisis exploratorio de datos) significa mirar los datos con calma antes de modelar: ver cómo se distribuyen, "
              "qué variables se parecen entre sí y si hay sorpresas. **Ojo:** que dos variables se muevan juntas (correlación) "
              "no significa que una cause la otra. Las correlaciones se calculan por **provincia (52)**, no por municipio, "
              "porque el clima, el suelo, la fibra y el agua solo existen a ese nivel y contarlos 8.000 veces distorsionaría los resultados."))
    prov = leer("warehouse/parquet/analytic_provincia_features.parquet")
    variables = {"poblacion_2025": ("Population", "Población"), "temp_media_c": ("Mean temperature (°C)", "Temperatura media (°C)"),
                 "temp_max_c": ("Max. temperature (°C)", "Temperatura máx. (°C)"), "hum_media_pct": ("Mean humidity (%)", "Humedad media (%)"),
                 "viento_medio_ms": ("Mean wind (m/s)", "Viento medio (m/s)"),
                 "dias_calor_extremo_por_estacion_anio": ("Extreme-heat days", "Días de calor extremo"),
                 "precio_suelo_eur_m2": ("Land (€/m²)", "Suelo (€/m²)"), "lineas_ftth": ("FTTH lines", "Líneas FTTH"),
                 "ftth_por_1000_hab": ("FTTH per 1,000 inhabitants", "FTTH por 1.000 hab."), "estaciones_5g": ("5G stations", "Estaciones 5G"),
                 "embalses_pct_llenado": ("Reservoir fill (%)", "Llenado de embalses (%)"),
                 "n_cpds_existentes": ("Existing data centers", "Centros de datos existentes"),
                 "tasa_paro_pct_2025": ("Unemployment rate 2025 (%)", "Tasa de paro 2025 (%)"),
                 "tasa_actividad_pct_2025": ("Activity rate 2025 (%)", "Tasa de actividad 2025 (%)"),
                 "indice_envejecimiento_2025": ("Aging 2025", "Envejecimiento 2025"),
                 "crecimiento_poblacion_2021_2025_pct": ("Population growth 2021-25 (%)", "Crecimiento de la población 2021-25 (%)"),
                 "pct_estudios_superiores_prov_2024": ("% higher education 2024", "% con estudios superiores 2024")}
    etiquetas = {t(*nombres): col for col, nombres in variables.items() if col in prov.columns}
    t1, t2, t3, t4, t5, t6 = st.tabs([t("Key findings", "Hallazgos clave"), t("Distributions", "Distribuciones"), t("Correlations", "Correlaciones"),
                                      t("Energy and climate", "Energía y clima"), t("Existing data centers", "Centros de datos existentes"),
                                      t("Exploratory ranking", "Ranking exploratorio")])
    with t1:
        explica(t("A summary in sentences of what the data say, generated with the real numbers every time the analysis is run.",
                  "Un resumen en frases de lo que dicen los datos, generado con los números reales cada vez que se ejecuta el análisis."))
        h = pd.read_csv(ROOT / "data" / "analysis" / "hallazgos_clave.csv")
        columna = "hallazgo_es" if ia.idioma() == "es" and "hallazgo_es" in h.columns else "hallazgo"
        for tema, g in h.groupby("tema", sort=False):
            st.subheader(TEMAS_HALLAZGOS.get(str(tema), str(tema)) if ia.idioma() == "es" else str(tema))
            for frase in g[columna]:
                st.markdown("- " + str(frase))
    with t2:
        explica(t("How each variable is distributed: where the values concentrate and whether there are extreme cases. A very "
                  "skewed variable (like population, with a few huge municipalities) needs special treatment in the models.",
                  "Cómo se distribuye cada variable: dónde se concentran los valores y si hay casos extremos. Una variable muy "
                  "asimétrica (como la población, con unos pocos municipios enormes) necesita un tratamiento especial en los modelos."))
        nombres_nivel = {"provincia": t("province", "provincia"), "municipio": t("municipality", "municipio")}
        nivel = st.radio(t("Level", "Nivel"), ["provincia", "municipio"], horizontal=True, format_func=nombres_nivel.get)
        df = prov if nivel == "provincia" else leer("warehouse/parquet/analytic_municipio_features.parquet")
        cols = [c for c in df.columns if df[c].dtype.kind in "fi" and not c.endswith("_key")]
        v = st.selectbox(t("Variable", "Variable"), cols)
        logx = st.checkbox(t("Logarithmic scale (useful for very skewed variables)", "Escala logarítmica (útil para variables muy asimétricas)"))
        grafico(px.histogram(df, x=v, nbins=40, log_x=logx, marginal="box"))
        d = leer("analysis/parquet/estadisticos_descriptivos.parquet")
        if "nivel" in d.columns:
            d = d[d["nivel"] == nivel]
        st.dataframe(d[d["variable"] == v], hide_index=True, width="stretch")
        st.caption(t("A skewness greater than 1 indicates a long right tail (a few very large values).",
                     "Una asimetría mayor que 1 indica una cola larga a la derecha (unos pocos valores muy grandes)."))
    with t3:
        explica(t("Each cell says how much two variables resemble each other across the 52 provinces (Spearman correlation): "
                  "1 = they rise together, -1 = one rises and the other falls, 0 = no relationship.",
                  "Cada celda dice cuánto se parecen dos variables entre las 52 provincias (correlación de Spearman): "
                  "1 = suben juntas, -1 = una sube y la otra baja, 0 = sin relación."))
        c = leer("analysis/parquet/correlaciones_provincia.parquet")
        if "variable" in c.columns:
            c = c.set_index("variable")
        grafico(px.imshow(c, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto", height=700))
        st.subheader(t("Pairs sorted by strength of the relationship", "Pares ordenados por la fuerza de la relación"))
        st.caption(t("With many pairs, some will come out 'significant' by chance; interpret them with caution.",
                     "Con muchos pares, algunos saldrán «significativos» por casualidad; interprétalos con cautela."))
        tabla_descarga(leer("analysis/parquet/correlaciones_pares.parquet"), "correlaciones_pares", 300)
        st.subheader(t("Compare two variables", "Compara dos variables"))
        a = st.selectbox(t("X axis", "Eje X"), list(etiquetas), index=1 if len(etiquetas) > 1 else 0)
        b = st.selectbox(t("Y axis", "Eje Y"), list(etiquetas), index=6 if len(etiquetas) > 6 else 0)
        grafico(px.scatter(prov, x=etiquetas[a], y=etiquetas[b], hover_name="provincia", labels={etiquetas[a]: a, etiquetas[b]: b}))
    with t4:
        explica(t("Relationship between the climate and the electricity system at national level, day by day.",
                  "Relación entre el clima y el sistema eléctrico a nivel nacional, día a día."))
        e = leer("analysis/parquet/energia_clima_diario.parquet")
        tramos = leer("analysis/parquet/demanda_por_tramo_temperatura.parquet")
        st.subheader(t("Demand is U-shaped against temperature", "La demanda tiene forma de U frente a la temperatura"))
        st.caption(t("Working days: more electricity is used when it is cold (heating) and when it is hot (cooling). A data center in a warm area "
                     "adds demand precisely in the most stressed months.",
                     "Días laborables: se usa más electricidad cuando hace frío (calefacción) y cuando hace calor (refrigeración). Un centro de datos en una zona cálida "
                     "suma demanda justo en los meses de más tensión."))
        st.dataframe(tramos, hide_index=True, width="stretch")
        numericas = [c for c in e.columns if e[c].dtype.kind in "fi"]
        x = st.selectbox(t("X axis", "Eje X"), numericas, index=0)
        y = st.selectbox(t("Y axis", "Eje Y"), numericas, index=min(1, len(numericas) - 1))
        grafico(px.scatter(e, x=x, y=y, opacity=0.5))
        tabla_descarga(leer("analysis/parquet/energia_clima_resumen.parquet"), "energia_clima_resumen", 280)
    with t5:
        explica(t("Compares the provinces that already have some data center with those that do not, to see what has mattered so far.",
                  "Compara las provincias que ya tienen algún centro de datos con las que no, para ver qué ha importado hasta ahora."))
        tabla_descarga(leer("analysis/parquet/cpds_vs_variables.parquet"), "cpds_vs_variables", 300)
        n = st.selectbox(t("Variable", "Variable"), list(etiquetas), index=1 if len(etiquetas) > 1 else 0, key="cpdvar")
        con, sin = t("With data center", "Con centro de datos"), t("Without data center", "Sin centro de datos")
        p2 = prov.assign(grupo=prov["n_cpds_existentes"].gt(0).map({True: con, False: sin}))
        grafico(px.box(p2, x="grupo", y=etiquetas[n], points="all", hover_name="provincia", labels={"grupo": t("Group", "Grupo"), etiquetas[n]: n}))
        st.caption(t("Few provinces have a data center, so this is a hint and not proof.",
                     "Pocas provincias tienen un centro de datos, así que esto es una pista y no una prueba."))
    with t6:
        explica(t("**Example** ranking with four factors (0 = worst, 1 = best): climate, land, connectivity and water. Move the "
                  "weights to see how it changes. **It is not the final model**: energy, regulatory risk and the "
                  "real weights are missing (Phase 5).",
                  "Ranking de **ejemplo** con cuatro factores (0 = peor, 1 = mejor): clima, suelo, conectividad y agua. Mueve los "
                  "pesos para ver cómo cambia. **No es el modelo final**: faltan la energía, el riesgo regulatorio y los "
                  "pesos reales (Fase 5)."))
        r = leer("analysis/parquet/ranking_preliminar_provincias.parquet")
        factores = [c for c in ["f_clima", "f_suelo", "f_conectividad", "f_agua"] if c in r.columns]
        etiq_factor = {"f_clima": t("Climate", "Clima"), "f_suelo": t("Land", "Suelo"), "f_conectividad": t("Connectivity", "Conectividad"),
                       "f_agua": t("Water", "Agua")}
        cols = st.columns(len(factores))
        w = {f: cols[i].slider(etiq_factor[f], 0, 10, 5) for i, f in enumerate(factores)}
        if sum(w.values()) == 0:
            st.warning(t("Set at least one weight above 0.", "Pon al menos un peso por encima de 0."))
        else:
            numerador = sum(r[k].fillna(0) * v for k, v in w.items())
            den = sum(r[k].notna() * v for k, v in w.items())
            r = r.assign(indice=(numerador / den.where(den > 0)).round(3)).sort_values("indice", ascending=False).reset_index(drop=True)
            grafico(px.bar(r.head(20), x="indice", y="provincia", orientation="h", height=600,
                           labels={"indice": t("Index (0-1)", "Índice (0-1)"), "provincia": ""}).update_yaxes(autorange="reversed"))
            tabla_descarga(r, "ranking_exploratorio")


def warehouse() -> None:
    st.header("🏛️ Data Warehouse")
    explica(t("The Data Warehouse is the 'tidy filing cabinet' where all the data is joined. It uses a star "
              "schema: **fact** tables (the measures, in orange) surrounded by **dimension** tables (the "
              "context: time, province, municipality, in blue). They are linked by a key, like a SQL JOIN.",
              "El Data Warehouse es el «archivador ordenado» donde se une todo el dato. Usa un esquema en "
              "estrella: tablas de **hechos** (las medidas, en naranja) rodeadas de tablas de **dimensión** (el "
              "contexto: tiempo, provincia, municipio, en azul). Se enlazan por una clave, como un JOIN de SQL."))
    img = Path(__file__).resolve().parent / "assets" / "star_schema.png"
    if img.exists():
        st.image(str(img), width="stretch")
    ficheros = sorted((WH / "parquet").glob("*.parquet"))
    nombre = st.selectbox(t("Table", "Tabla"), [f.stem for f in ficheros])
    df = pd.read_parquet(WH / "parquet" / f"{nombre}.parquet")
    tipo = (t("Facts", "Hechos") if nombre.startswith("fact") else t("Dimension", "Dimensión") if nombre.startswith("dim")
            else t("Analytical", "Analítica"))
    metricas([(t("Rows", "Filas"), num(len(df), 0)), (t("Columns", "Columnas"), df.shape[1]), (t("Type", "Tipo"), tipo)])
    tabla_descarga(df.head(2000), nombre)
    st.subheader(t("SQL query (read-only)", "Consulta SQL (solo lectura)"))
    st.caption(t("Write a SELECT query on the warehouse tables. Prepared example: the coldest provinces.",
                 "Escribe una consulta SELECT sobre las tablas del warehouse. Ejemplo preparado: las provincias más frías."))
    sql = st.text_area("SQL", """SELECT p.provincia, ROUND(AVG(c.temp_media),1) AS temp_media_c
FROM fact_clima_provincia_mes c JOIN dim_provincia p USING (provincia_key)
GROUP BY p.provincia ORDER BY temp_media_c LIMIT 10""", height=130)
    if st.button(t("Run", "Ejecutar")):
        if not sql.strip().lower().startswith("select"):
            st.error(t("Only SELECT queries are allowed.", "Solo se permiten consultas SELECT."))
        else:
            try:
                con = duckdb.connect(str(WH / "cpd_dwh.duckdb"), read_only=True)
                st.dataframe(con.execute(sql).df(), width="stretch")
                con.close()
            except Exception as exc:  # muestra el error de SQL al usuario
                st.error(str(exc))


def calidad() -> None:
    st.header(t("✅ Data quality", "✅ Calidad de los datos"))
    explica(t("How many rows each original file had and how many were left after cleaning, and what % of values are "
              "empty (nulls). A null is not an error: sometimes the source has no data.",
              "Cuántas filas tenía cada fichero original y cuántas quedaron tras la limpieza, y qué % de valores están "
              "vacíos (nulos). Un nulo no es un error: a veces la fuente no tiene el dato."))
    inf = pd.read_csv(ROOT / "data" / "clean" / "informe_calidad.csv")
    tabla_descarga(inf, "informe_calidad", 600)
    grafico(px.bar(inf.sort_values("pct_nulos", ascending=False), x="dataset", y="pct_nulos",
                   labels={"pct_nulos": t("% nulls", "% de nulos"), "dataset": "Dataset"}))
    st.subheader(t("Known limitations", "Limitaciones conocidas"))
    st.markdown(t("""
- The INE files do not include a municipality code: they were joined by name to the master table (17 repeated names are left out).
- `Tasa_Desempleo_ine` does **not** contain unemployment (it is population aged 15+ by age and education); another source is needed.
- Education level only for ~4,100 municipalities; aging only for the province of Valencia.
- Climate, land, telecom and water are at **province** level; all the municipalities of a province share the value.
- Provincial electricity demand is an estimate based on coefficients, not a measured figure.
- The reservoirs are a single snapshot (November 2026), not a time series.
- Municipalities have no coordinates: distances to IXPs and to data centers are not computed yet.""", """
- Los ficheros del INE no incluyen el código de municipio: se unieron por nombre a la tabla maestra (se dejan fuera 17 nombres repetidos).
- `Tasa_Desempleo_ine` **no** contiene el paro (es población de 15 años o más por edad y nivel educativo); hace falta otra fuente.
- El nivel educativo solo existe para unos 4.100 municipios; el envejecimiento, solo para la provincia de Valencia.
- Clima, suelo, telecomunicaciones y agua son a nivel de **provincia**; todos los municipios de una provincia comparten el valor.
- La demanda eléctrica provincial es una estimación basada en coeficientes, no una cifra medida.
- Los embalses son una única foto (noviembre de 2026), no una serie temporal.
- Los municipios no tienen coordenadas: aún no se calculan las distancias a los IXP ni a los centros de datos."""))


# Lo esencial para un usuario: el chat (se abre por defecto), el simulador manual y el dashboard de modelos.
# Las claves son el texto en inglés (es lo que usan las pruebas); en español se muestra la traducción de ETIQUETAS_ES.
ESENCIALES = {"💬 Assistant": asistente, "🧪 Data center simulator": simulador, "📊 Model dashboard": dashboard_modelos}
# Para el equipo: el explorador de datos de las fases 1-4
EQUIPO = {"🏠 Home": inicio, "⚡ Energy": energia, "🌡️ Climate": clima, "💧 Water": agua, "👥 Demography": demografia,
          "🏗️ Land": suelo, "📡 Telecommunications": telecom, "🗺️ Municipalities": municipios,
          "🔬 Analysis (Phase 4)": analisis, "🏛️ Data Warehouse": warehouse, "✅ Data quality": calidad}
VISTA_EQUIPO = "🗄️ Data and analysis (team)"
ETIQUETAS_ES = {"💬 Assistant": "💬 Asistente", "🧪 Data center simulator": "🧪 Simulador de centros de datos", "📊 Model dashboard": "📊 Panel de modelos",
                VISTA_EQUIPO: "🗄️ Datos y análisis (equipo)", "🏠 Home": "🏠 Inicio", "⚡ Energy": "⚡ Energía", "🌡️ Climate": "🌡️ Clima",
                "💧 Water": "💧 Agua", "👥 Demography": "👥 Demografía", "🏗️ Land": "🏗️ Suelo", "📡 Telecommunications": "📡 Telecomunicaciones",
                "🗺️ Municipalities": "🗺️ Municipios", "🔬 Analysis (Phase 4)": "🔬 Análisis (Fase 4)", "🏛️ Data Warehouse": "🏛️ Data Warehouse",
                "✅ Data quality": "✅ Calidad de los datos"}


def etiqueta(clave: str, idioma: str = "en") -> str:
    """Texto de un elemento del menú en el idioma elegido (el idioma se fija con `partial` al dibujar el menú)."""
    return ETIQUETAS_ES.get(clave, clave) if idioma == "es" else clave


if __name__ == "__main__":
    st.sidebar.title("CPD · Data centers")
    vista = st.sidebar.radio(t("What do you want to do?", "¿Qué quieres hacer?"), [*ESENCIALES, VISTA_EQUIPO], format_func=partial(etiqueta, idioma=ia.idioma()))
    pagina = ESENCIALES.get(vista)
    if pagina is None:
        st.sidebar.divider()
        seccion = st.sidebar.selectbox(t("Data section", "Sección de datos"), list(EQUIPO), format_func=partial(etiqueta, idioma=ia.idioma()))
        pagina = EQUIPO[seccion]
    with st.sidebar:
        ia.selector("idioma_barra")                          # el conmutador de idioma va el último para no mover los menús de arriba
    st.sidebar.caption(t("Project 3 · Master's in AI and Big Data", "Proyecto 3 · Máster en IA y Big Data"))
    with ia.en_idioma(ia.idioma()):                          # los textos que redacta el motor salen en el idioma elegido
        pagina()
