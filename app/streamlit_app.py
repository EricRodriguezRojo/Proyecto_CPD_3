"""
Explorador de datos del Proyecto 3 (CPD) - Streamlit.

Qué hace : muestra, sección por sección (energía, clima, agua, demografía, suelo, telecomunicaciones),
           los datos limpios y el Data Warehouse, con una explicación en lenguaje llano de cada gráfico.
Entrada  : data/clean/parquet/**  y  data/warehouse/{parquet,cpd_dwh.duckdb}
           (se generan con etl/limpieza_datasets.py, etl/territorio.py y etl/construir_dwh.py)
Ejecutar : streamlit run app/streamlit_app.py        (o doble clic en lanzar_app.bat)
"""
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean" / "parquet"
WH = ROOT / "data" / "warehouse"
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]

st.set_page_config(page_title="CPD - Explorador de datos", page_icon="🗄️", layout="wide")


# ----------------------------------------------------------------------------- utilidades
@st.cache_data(show_spinner=False)
def leer(ruta: str, columnas: tuple | None = None) -> pd.DataFrame:
    """Lee un Parquet (ruta relativa a data/) usando solo las columnas necesarias."""
    return pd.read_parquet(ROOT / "data" / ruta, columns=list(columnas) if columnas else None)


@st.cache_data(show_spinner=False)
def provincias() -> pd.DataFrame:
    return leer("warehouse/parquet/dim_provincia.parquet")


def explica(texto: str) -> None:
    """Caja azul con la explicación en lenguaje llano de lo que se está viendo."""
    st.info("📖 **Qué estás viendo:** " + texto)


def tabla_descarga(df: pd.DataFrame, nombre: str, alto: int = 350) -> None:
    """Muestra la tabla y un botón para bajarla en CSV."""
    st.dataframe(df, width="stretch", height=alto)
    st.download_button("⬇️ Descargar CSV", df.to_csv(index=False).encode("utf-8"), f"{nombre}.csv", "text/csv",
                       key=f"dl_{nombre}")
    st.caption(f"{len(df):,} filas × {df.shape[1]} columnas")


def metricas(items: list[tuple]) -> None:
    for col, (titulo, valor) in zip(st.columns(len(items)), items):
        col.metric(titulo, valor)


# ----------------------------------------------------------------------------- secciones
def inicio() -> None:
    st.title("🗄️ Plataforma de viabilidad para instalar un CPD")
    st.write("Explorador de los datos recopilados, limpiados y organizados en las **Fases 1-4**. "
             "Usa el menú de la izquierda para ver cada sección. En cada pantalla encontrarás una caja azul "
             "que explica qué estás viendo, y puedes descargar cualquier tabla en CSV.")
    inf = pd.read_csv(ROOT / "data" / "clean" / "informe_calidad.csv")
    metricas([("Tablas limpias", len(inf)), ("Filas limpias (total)", f"{int(inf['filas_clean'].sum()):,}"),
              ("Municipios (maestra INE)", "8.132"), ("Provincias", 52)])
    st.subheader("Fases del proyecto")
    st.table(pd.DataFrame({
        "Fase": ["1", "2", "3", "4", "5", "6"],
        "Qué es": ["Búsqueda de datasets", "Descarga, limpieza y transformación (CSV + Parquet)",
                   "Tabla maestra de municipios y Data Warehouse", "Análisis exploratorio y correlaciones",
                   "Modelos de Machine Learning y series temporales", "Simulador de escenarios y dashboards"],
        "Estado": ["✅ Hecha", "✅ Hecha", "✅ Hecha", "✅ Hecha", "⏳ Pendiente", "⏳ Pendiente"]}))
    st.subheader("Qué datos hay")
    st.table(pd.DataFrame({
        "Sección": ["⚡ Energía", "🌡️ Clima", "💧 Agua", "👥 Demografía", "🏗️ Suelo", "📡 Telecomunicaciones"],
        "Por qué importa para un CPD": [
            "Un CPD consume mucha electricidad: hay que saber demanda, renovables y precio.",
            "Un clima frío abarata la refrigeración; el calor extremo la encarece.",
            "La refrigeración consume agua: importa el estado de los embalses y la sequía.",
            "Población, estudios y envejecimiento: disponibilidad de personal y atractivo de la zona.",
            "El precio del suelo condiciona la inversión inicial.",
            "Fibra, 5G y puntos de intercambio (IXP) determinan la latencia y conectividad."],
        "Fuente": ["Red Eléctrica (ESIOS)", "AEMET", "MITECO, INE", "INE", "MIVAU", "CNMC, PeeringDB"]}))


def energia() -> None:
    st.header("⚡ Energía")
    explica("Datos horarios de Red Eléctrica (2020-2025): demanda eléctrica, generación eólica y solar (MW) y precio "
            "de la energía (€/MWh). Sirven para saber cuánta electricidad hay y cuánto cuesta.")
    series = {"Demanda eléctrica (MW)": ("demanda_electrica", "demanda_electrica_mw"),
              "Generación eólica (MW)": ("generacion_eolica", "generacion_eolica_mw"),
              "Generación solar (MW)": ("generacion_solar", "generacion_solar_mw"),
              "Precio de la energía (€/MWh)": ("precio_energia", "precio_energia_eur_mwh")}
    nombre = st.selectbox("Serie", list(series))
    carpeta, col = series[nombre]
    df = leer(f"clean/parquet/energia/{carpeta}/{carpeta}.parquet")
    anios = st.slider("Años", 2020, 2025, (2020, 2025))
    df = df[df["anio"].between(*anios)]
    t1, t2, t3, t4 = st.tabs(["Evolución", "Patrón horario y estacional", "Cambio vs año anterior", "Demanda por provincia"])
    with t1:
        explica("Cada punto es la media diaria. Muestra tendencias, estacionalidad (más demanda en invierno y verano) "
                "y picos.")
        d = df.set_index("fecha_local")[col].resample("D").mean().reset_index()
        st.plotly_chart(px.line(d, x="fecha_local", y=col, labels={"fecha_local": "Fecha", col: nombre}),
                        width="stretch")
        a = df.groupby("anio")[col].agg(["mean", "max", "min"]).round(1).reset_index()
        metricas([("Media", f"{df[col].mean():,.1f}"), ("Máximo", f"{df[col].max():,.1f}"),
                  ("Mínimo", f"{df[col].min():,.1f}"), ("Horas marcadas como atípicas", int(df["outlier"].sum()))])
        st.dataframe(a.rename(columns={"anio": "Año", "mean": "Media", "max": "Máx", "min": "Mín"}), hide_index=True)
    with t2:
        explica("Mapa de calor: media por hora del día (filas) y mes (columnas). Más oscuro = valor más alto. "
                "Permite ver, por ejemplo, a qué horas se concentra la demanda.")
        h = df.pivot_table(index="hora", columns="mes", values=col, aggfunc="mean")
        h.columns = [MESES[m - 1] for m in h.columns]
        st.plotly_chart(px.imshow(h, aspect="auto", color_continuous_scale="YlOrRd", origin="lower",
                                  labels={"x": "Mes", "y": "Hora", "color": nombre}), width="stretch")
        e = df.groupby("estacion")[col].mean().round(1).reindex(["invierno", "primavera", "verano", "otoño"])
        st.plotly_chart(px.bar(e, labels={"value": nombre, "estacion": "Estación"}), width="stretch")
    with t3:
        explica("Diferencia respecto al mismo día de la semana del año anterior (364 días antes), en %. "
                "Valores positivos = este año hay más que el anterior. También se calcula la desviación frente a "
                "la media mensual (columna desv_vs_media_mensual en la tabla).")
        d = df.dropna(subset=["dif_vs_364d_pct"]).set_index("fecha_local")["dif_vs_364d_pct"].resample("ME").mean().reset_index()
        st.plotly_chart(px.bar(d, x="fecha_local", y="dif_vs_364d_pct",
                               labels={"fecha_local": "Mes", "dif_vs_364d_pct": "% vs año anterior"}),
                        width="stretch")
    with t4:
        explica("La demanda peninsular se reparte por provincia con unos coeficientes de consumo (por ejemplo, Madrid "
                "consume el 15,78 %). Son valores estimados, no medidos por provincia.")
        dp = leer("clean/parquet/energia/demanda_electrica/demanda_provincial_diaria.parquet")
        dp["anio"] = dp["fecha"].dt.year
        an = dp.groupby(["anio", "provincia"], as_index=False)["demanda_provincia_mwh"].sum()
        ay = st.selectbox("Año", sorted(an["anio"].unique(), reverse=True))
        top = an[an["anio"] == ay].sort_values("demanda_provincia_mwh", ascending=False)
        st.plotly_chart(px.bar(top, x="provincia", y="demanda_provincia_mwh",
                               labels={"demanda_provincia_mwh": "MWh", "provincia": ""}), width="stretch")
    with st.expander("Ver tabla de datos"):
        tabla_descarga(df.drop(columns=["fecha_utc"]).head(5000), f"energia_{carpeta}")
        st.caption("Se muestran las primeras 5.000 filas; el CSV completo está en data/clean/csv/energia/.")


def clima() -> None:
    st.header("🌡️ Clima")
    explica("Datos diarios de AEMET (2020-2025) resumidos por provincia y mes. Un clima frío y poco húmedo abarata "
            "la refrigeración de un CPD; el calor extremo (≥ 35 °C) la encarece.")
    c = leer("warehouse/parquet/fact_clima_provincia_mes.parquet").merge(provincias(), on="provincia_key")
    c["anio"], c["mes"] = c["tiempo_key"] // 10000, (c["tiempo_key"] // 100) % 100
    t1, t2, t3 = st.tabs(["Ranking de provincias", "Evolución mensual", "Calor extremo"])
    with t1:
        explica("Provincias ordenadas por temperatura media en el periodo elegido. Las más frías (arriba) son "
                "las más favorables para refrigerar.")
        ar = st.slider("Años", 2020, 2025, (2024, 2025), key="cl_a")
        r = c[c["anio"].between(*ar)].groupby("provincia", as_index=False).agg(
            temp_media=("temp_media", "mean"), temp_max=("temp_max", "mean"), humedad=("hum_media", "mean"),
            viento=("viento_medio", "mean")).round(2).sort_values("temp_media")
        st.plotly_chart(px.bar(r, x="temp_media", y="provincia", orientation="h", height=900,
                               labels={"temp_media": "Temperatura media (°C)", "provincia": ""}),
                        width="stretch")
        tabla_descarga(r, "clima_ranking_provincias")
    with t2:
        explica("Temperatura media, máxima y mínima de cada mes en las provincias que elijas.")
        sel = st.multiselect("Provincias", sorted(c["provincia"].unique()), default=["Madrid", "Soria", "Sevilla"])
        d = c[c["provincia"].isin(sel)].copy()
        d["fecha"] = pd.to_datetime(dict(year=d["anio"], month=d["mes"], day=1))
        var = st.selectbox("Variable", ["temp_media", "temp_max", "temp_min", "hum_media", "viento_medio"])
        st.plotly_chart(px.line(d.sort_values("fecha"), x="fecha", y=var, color="provincia"), width="stretch")
    with t3:
        explica("Número de días de calor extremo (≥ 35 °C) sumados en todas las estaciones de la provincia, dividido "
                "entre el nº de estaciones: es un índice de intensidad, no un recuento de días exacto.")
        e = c.groupby(["provincia", "anio"], as_index=False).agg(d=("dias_calor_extremo_estaciones", "sum"),
                                                                  n=("n_estaciones", "sum"))
        e["dias_por_estacion_y_anio"] = (e["d"] / e["n"] * 12).round(1)
        ay = st.selectbox("Año", sorted(e["anio"].unique(), reverse=True), key="cl_ext")
        x = e[e["anio"] == ay].sort_values("dias_por_estacion_y_anio", ascending=False).head(20)
        st.plotly_chart(px.bar(x, x="provincia", y="dias_por_estacion_y_anio"), width="stretch")


def agua() -> None:
    st.header("💧 Agua")
    explica("Un CPD con refrigeración evaporativa consume mucha agua. Aquí ves el estado de los embalses "
            "(MITECO) y los indicadores de agua del INE por comunidad autónoma.")
    t1, t2, t3 = st.tabs(["Mapa de embalses", "Por provincia y sequía", "Indicadores INE"])
    with t1:
        explica("Cada círculo es un embalse; el color indica su % de llenado (rojo = bajo) y el tamaño su capacidad.")
        e = leer("clean/parquet/agua/embalses_estado_actual_coordenadas.parquet").dropna(subset=["latitude", "longitude"]).assign(capacity_hm3=lambda x: x["capacity_hm3"].fillna(1))
        f = px.scatter_map(e, lat="latitude", lon="longitude", color="fill_percentage", size="capacity_hm3",
                           hover_name="name", hover_data=["province", "basin", "volume_hm3"], zoom=4.8,
                           color_continuous_scale="RdYlBu", range_color=(0, 100), height=600)
        st.plotly_chart(f, width="stretch")
    with t2:
        explica("Llenado actual de los embalses de cada provincia frente a su media de los últimos 10 años. "
                "Anomalía positiva = más agua de lo habitual; negativa = riesgo de sequía.")
        a = leer("warehouse/parquet/fact_agua_provincia.parquet").merge(provincias(), on="provincia_key")
        a = a.sort_values("anomalia_pct")
        st.plotly_chart(px.bar(a, x="provincia", y="anomalia_pct", color="anomalia_pct",
                               color_continuous_scale="RdYlGn", labels={"anomalia_pct": "Anomalía (puntos %)"}),
                        width="stretch")
        tabla_descarga(a[["provincia", "n_embalses", "capacidad_hm3", "volumen_hm3", "pct_llenado", "media10_pct",
                          "anomalia_pct"]], "agua_provincias")
    with t3:
        explica("Indicadores bienales (2018-2024) del INE sobre el agua: volumen disponible, suministrado, pérdidas...")
        i = leer("clean/parquet/agua/agua_ine_ccaa.parquet")
        ind = st.selectbox("Indicador", sorted(i["indicador"].unique()))
        d = i[(i["indicador"] == ind) & (i["territorio"] != "España")].dropna(subset=["valor"])
        st.plotly_chart(px.line(d, x="anio", y="valor", color="territorio", markers=True), width="stretch")


def demografia() -> None:
    st.header("👥 Demografía")
    explica("Datos del INE por municipio: población, estudios y envejecimiento. Indican la disponibilidad de "
            "personal cualificado y el tamaño del entorno.")
    t1, t2, t3, t4 = st.tabs(["Población", "Nivel de estudios", "Envejecimiento", "Provincias (paro, estudios, serie)"])
    with t1:
        explica("Población por municipio y sexo. Busca un municipio o mira los más grandes.")
        p = leer("clean/parquet/demografia/poblacion_municipio.parquet")
        p = p[p["sexo"] == "Total"]
        an = st.selectbox("Año", sorted(p["anio"].unique(), reverse=True))
        p = p[p["anio"] == an]
        n = st.slider("Nº de municipios a mostrar", 5, 50, 15)
        top = p.sort_values("poblacion", ascending=False).head(n)
        st.plotly_chart(px.bar(top, x="poblacion", y="municipio", orientation="h", height=max(350, n * 25)),
                        width="stretch")
        b = st.text_input("Buscar municipio (nombre)")
        if b:
            tabla_descarga(p[p["municipio"].str.contains(b, case=False, na=False)], "poblacion_busqueda")
        st.caption("Aviso: hay nombres repetidos en varias provincias (columna n_homonimo).")
    with t2:
        explica("% de la población de 15 años o más con estudios superiores (FP superior, grado, máster, "
                "doctorado). Solo está disponible para unos 4.100 municipios, sobre todo los grandes.")
        a = leer("warehouse/parquet/analytic_municipio_features.parquet",
                 ("municipio", "provincia", "poblacion_total", "pct_estudios_superiores")).dropna(subset=["pct_estudios_superiores"])
        st.plotly_chart(px.histogram(a, x="pct_estudios_superiores", nbins=40,
                                     labels={"pct_estudios_superiores": "% con estudios superiores"}),
                        width="stretch")
        tabla_descarga(a.sort_values("pct_estudios_superiores", ascending=False).head(200), "estudios_superiores_top")
    with t3:
        explica("Porcentaje de población de 65 años o más. Este fichero solo cubre los 267 municipios de la "
                "provincia de Valencia (limitación de la fuente).")
        e = leer("clean/parquet/demografia/indice_envejecimiento.parquet")
        st.plotly_chart(px.scatter(e, x="poblacion_total", y="pct_mayores_65", hover_name="municipio", log_x=True),
                        width="stretch")
        tabla_descarga(e.sort_values("pct_mayores_65", ascending=False), "envejecimiento")
    with t4:
        explica("Datos del INE por **provincia** con varios años: población trimestral 2020-2026, paro real, nivel de estudios "
                "2021-2024 y envejecimiento 2020-2026. Resuelven en parte la falta de historia del dato municipal.")
        prov = leer("warehouse/parquet/analytic_provincia_features.parquet")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Tasa de paro 2025 (%)")
            st.plotly_chart(px.bar(prov.sort_values("tasa_paro_pct_2025").dropna(subset=["tasa_paro_pct_2025"]),
                                   x="tasa_paro_pct_2025", y="provincia", orientation="h", height=900)
                            .update_layout(yaxis_title=None), width="stretch")
        with c2:
            st.subheader("Índice de envejecimiento 2025")
            st.plotly_chart(px.bar(prov.sort_values("indice_envejecimiento_2025").dropna(subset=["indice_envejecimiento_2025"]),
                                   x="indice_envejecimiento_2025", y="provincia", orientation="h", height=900)
                            .update_layout(yaxis_title=None), width="stretch")
        st.caption("Paro: media de los cuatro trimestres de 2025 (ambos sexos). Envejecimiento: indicador del INE de estructura "
                   "de la población (valores más altos = más mayores por cada joven).")
        st.subheader("Evolución en el tiempo")
        nombre = st.selectbox("Provincia", sorted(prov["provincia"]), index=sorted(prov["provincia"]).index("Madrid"))
        cod = str(int(prov.loc[prov["provincia"] == nombre, "provincia_key"].iloc[0])).zfill(2)
        pob = leer("clean/parquet/demografia/poblacion_provincia_trimestral.parquet")
        pob = pob[(pob["cod_provincia"] == cod) & (pob["sexo"] == "Total") & (pob["nacionalidad"] == "Total")
                  & (pob["lugar_nacimiento"] == "Total")]
        paro = leer("clean/parquet/demografia/paro_provincia_trimestral.parquet")
        paro = paro[(paro["cod_provincia"] == cod) & (paro["sexo"] == "Ambos sexos")]
        paro = paro.assign(periodo=paro["anio"].astype(str) + " " + paro["trimestre"])
        g1, g2 = st.columns(2)
        g1.plotly_chart(px.line(pob.sort_values("fecha"), x="fecha", y="poblacion", markers=True,
                                title=f"Población de {nombre}"), width="stretch")
        g2.plotly_chart(px.line(paro.sort_values(["anio", "trimestre"]), x="periodo", y="valor_pct", color="indicador",
                                title=f"Actividad, empleo y paro en {nombre} (%)"), width="stretch")
        tabla_descarga(prov[["provincia", "poblacion_2025", "crecimiento_poblacion_2021_2025_pct", "tasa_paro_pct_2025",
                             "tasa_actividad_pct_2025", "indice_envejecimiento_2025", "pct_estudios_superiores_prov_2024"]],
                       "demografia_provincial")
        st.caption("Aviso: Baleares, Canarias, Ceuta y Melilla están incluidas; la columna 'peninsular' de las tablas clean "
                   "permite quedarse solo con las 47 peninsulares, como sugiere la nota del equipo.")


def suelo() -> None:
    st.header("🏗️ Precio del suelo")
    explica("Precio medio del suelo urbano en €/m² (Ministerio de Vivienda). Un suelo más barato reduce la "
            "inversión inicial del CPD.")
    t = leer("clean/parquet/suelo/precio_suelo_trimestral.parquet")
    t["periodo"] = t["anio"].astype(str) + " T" + t["trimestre"].astype(str)
    t1, t2 = st.tabs(["Ranking 2025", "Evolución"])
    with t1:
        a = leer("clean/parquet/suelo/precio_suelo_anual_2021_2025.parquet")
        a = a[a["anio"] == a["anio"].max()].sort_values("precio_eur_m2")
        st.plotly_chart(px.bar(a, x="precio_eur_m2", y="territorio", color="nivel", orientation="h", height=1100,
                               labels={"precio_eur_m2": "€/m²", "territorio": ""}), width="stretch")
        st.caption("'nivel' distingue provincia, comunidad autónoma y total nacional.")
    with t2:
        explica("Evolución trimestral desde 2004. Se aprecia el efecto de la crisis de 2008.")
        sel = st.multiselect("Territorios", sorted(t["territorio"].unique()), default=["TOTAL NACIONAL", "Madrid (Comunidad de)"])
        d = t[t["territorio"].isin(sel)].copy()
        d["fecha"] = pd.PeriodIndex(d["anio"].astype(str) + "Q" + d["trimestre"].astype(str), freq="Q").to_timestamp()
        st.plotly_chart(px.line(d.sort_values("fecha"), x="fecha", y="precio_eur_m2", color="territorio"),
                        width="stretch")


def telecom() -> None:
    st.header("📡 Telecomunicaciones")
    explica("Un CPD necesita fibra, buena cobertura móvil y cercanía a puntos de intercambio de tráfico (IXP). "
            "Datos de la CNMC por provincia y de PeeringDB (centros de datos e IXP existentes).")
    t1, t2, t3 = st.tabs(["Fibra y 5G", "Centros de datos existentes", "Puntos de intercambio (IXP)"])
    with t1:
        f = leer("warehouse/parquet/fact_telecom_provincia_anio.parquet").merge(provincias(), on="provincia_key")
        f["anio"] = f["tiempo_key"] // 10000
        ay = st.selectbox("Año", sorted(f["anio"].unique(), reverse=True))
        var = st.selectbox("Indicador", ["lineas_ftth", "penetracion_ftth_pct", "estaciones_5g", "estaciones_lte",
                                          "accesos_ftth_y_fttn"])
        explica("Líneas de fibra (FTTH), % de penetración, estaciones base 5G/LTE y accesos instalados por provincia.")
        d = f[f["anio"] == ay].sort_values(var, ascending=False)
        st.plotly_chart(px.bar(d, x="provincia", y=var), width="stretch")
        tabla_descarga(d[["provincia", "anio", "lineas_ftth", "penetracion_ftth_pct", "n_operadores", "estaciones_5g",
                          "estaciones_lte", "accesos_ftth_y_fttn"]], "telecom_provincias")
    with t2:
        explica("72 centros de datos interconectados en España (competencia y ecosistema). El tamaño indica el nº de "
                "redes conectadas.")
        c = leer("clean/parquet/telecomunicaciones/cpds_existentes.parquet")
        st.plotly_chart(px.scatter_map(c, lat="latitude", lon="longitude", size="net_count", color="ix_count",
                                       hover_name="name", hover_data=["city", "provincia"], zoom=4.8, height=550),
                        width="stretch")
        n = c.groupby("provincia", as_index=False).size().sort_values("size", ascending=False)
        st.plotly_chart(px.bar(n, x="provincia", y="size", labels={"size": "Nº de CPDs"}), width="stretch")
    with t3:
        explica("Los 18 puntos neutros de Internet en España (Madrid, Barcelona, Valencia...). Cuanto más cerca esté un "
                "CPD de uno, menor latencia. Aún no calculamos distancias: faltan coordenadas de los municipios.")
        tabla_descarga(leer("clean/parquet/telecomunicaciones/nodos_ixp.parquet"), "nodos_ixp")


def municipios() -> None:
    st.header("🗺️ Explorador de municipios")
    explica("Una fila por municipio con todos los indicadores unidos (tabla analítica del Data Warehouse). "
            "Los datos de clima, suelo, fibra y agua son de la **provincia** del municipio (las fuentes no "
            "llegan a más detalle). Filtra, ordena y compara.")
    a = leer("warehouse/parquet/analytic_municipio_features.parquet")
    c1, c2 = st.columns(2)
    provs = c1.multiselect("Provincia", sorted(a["provincia"].unique()))
    pmin = c2.number_input("Población mínima", 0, 4_000_000, 0, step=1000)
    d = a[(a["poblacion_total"].fillna(0) >= pmin)]
    if provs:
        d = d[d["provincia"].isin(provs)]
    t1, t2, t3, t4 = st.tabs(["Tabla", "Comparar dos variables", "Correlaciones", "Ficha de un municipio"])
    with t1:
        tabla_descarga(d.sort_values("poblacion_total", ascending=False), "municipios_filtrados", 500)
    num = [c for c in a.columns if a[c].dtype.kind in "fi" and c != "municipio_key"]
    with t2:
        explica("Cada punto es un municipio. Elige qué variable va en cada eje para ver relaciones (por ejemplo, "
                "temperatura frente a precio del suelo).")
        x = st.selectbox("Eje X", num, index=num.index("temp_media_c"))
        y = st.selectbox("Eje Y", num, index=num.index("precio_suelo_eur_m2"))
        st.plotly_chart(px.scatter(d.assign(poblacion_total=d["poblacion_total"].fillna(1)), x=x, y=y, color="provincia", hover_name="municipio", size="poblacion_total",
                                   size_max=30), width="stretch")
    with t3:
        explica("Cuánto se parecen entre sí las variables (1 = suben juntas, -1 = una sube y la otra baja, 0 = sin "
                "relación). Es un primer vistazo; el análisis completo llega en la Fase 4. Como varias variables son "
                "de provincia, los valores se repiten entre municipios de la misma provincia.")
        corr = d[num].corr().round(2)
        st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1, text_auto=True, aspect="auto",
                                  height=650), width="stretch")
    with t4:
        nombre = st.selectbox("Municipio", sorted(a["municipio"].unique()),
                              index=sorted(a["municipio"].unique()).index("Zaragoza"))
        fila = a[a["municipio"] == nombre]
        if len(fila) > 1:
            st.warning("Hay varios municipios con este nombre; se muestran todos.")
        for _, r in fila.iterrows():
            st.subheader(f"{r['municipio']} ({r['provincia']}) - código INE {r['cod_ine']}")
            metricas([("Población", f"{r['poblacion_total']:,.0f}" if pd.notna(r["poblacion_total"]) else "n/d"),
                      ("Temp. media °C", f"{r['temp_media_c']:.1f}"),
                      ("Suelo €/m² (prov.)", f"{r['precio_suelo_eur_m2']:.0f}" if pd.notna(r["precio_suelo_eur_m2"]) else "n/d"),
                      ("Líneas FTTH (prov.)", f"{r['lineas_ftth']:,.0f}")])
            st.dataframe(r.to_frame("valor").astype(str), width="stretch")


def analisis() -> None:
    st.header("🔬 Análisis exploratorio (Fase 4)")
    explica("El **EDA** (análisis exploratorio) consiste en mirar los datos con calma antes de modelar: ver cómo se reparten, "
            "qué variables se parecen entre sí y si hay sorpresas. **Ojo:** que dos variables se muevan juntas (correlación) "
            "no significa que una cause la otra. Las correlaciones se calculan por **provincia (52)**, no por municipio, "
            "porque clima, suelo, fibra y agua solo existen a ese nivel y contarlos 8.000 veces falsearía los resultados.")
    prov = leer("warehouse/parquet/analytic_provincia_features.parquet")
    etiquetas = {"Población": "poblacion_2025", "Temperatura media (°C)": "temp_media_c", "Temperatura máx. (°C)": "temp_max_c",
                 "Humedad media (%)": "hum_media_pct", "Viento medio (m/s)": "viento_medio_ms",
                 "Días calor extremo": "dias_calor_extremo_por_estacion_anio", "Suelo (€/m²)": "precio_suelo_eur_m2",
                 "Líneas FTTH": "lineas_ftth", "FTTH por 1.000 hab.": "ftth_por_1000_hab", "Estaciones 5G": "estaciones_5g",
                 "Embalses % llenado": "embalses_pct_llenado", "CPDs existentes": "n_cpds_existentes",
                 "Tasa de paro 2025 (%)": "tasa_paro_pct_2025", "Tasa de actividad 2025 (%)": "tasa_actividad_pct_2025",
                 "Envejecimiento 2025": "indice_envejecimiento_2025",
                 "Crecimiento población 2021-25 (%)": "crecimiento_poblacion_2021_2025_pct",
                 "% estudios superiores 2024": "pct_estudios_superiores_prov_2024"}
    etiquetas = {k: v for k, v in etiquetas.items() if v in prov.columns}
    t1, t2, t3, t4, t5, t6 = st.tabs(["Hallazgos clave", "Distribuciones", "Correlaciones", "Energía y clima",
                                       "CPDs existentes", "Ranking exploratorio"])
    with t1:
        explica("Resumen en frases de lo que dicen los datos, generado con los números reales cada vez que se ejecuta el análisis.")
        h = pd.read_csv(ROOT / "data" / "analysis" / "hallazgos_clave.csv")
        for tema, g in h.groupby("tema", sort=False):
            st.subheader(str(tema))
            for t in g["hallazgo"]:
                st.markdown("- " + str(t))
    with t2:
        explica("Cómo se reparte cada variable: dónde se concentran los valores y si hay casos extremos. Una variable muy "
                "sesgada (como la población, con unos pocos municipios enormes) necesita tratamiento especial en los modelos.")
        nivel = st.radio("Nivel", ["provincia", "municipio"], horizontal=True)
        df = prov if nivel == "provincia" else leer("warehouse/parquet/analytic_municipio_features.parquet")
        cols = [c for c in df.columns if df[c].dtype.kind in "fi" and not c.endswith("_key")]
        v = st.selectbox("Variable", cols)
        logx = st.checkbox("Escala logarítmica (útil para variables muy sesgadas)")
        st.plotly_chart(px.histogram(df, x=v, nbins=40, log_x=logx, marginal="box"), width="stretch")
        d = leer("analysis/parquet/estadisticos_descriptivos.parquet")
        if "nivel" in d.columns:
            d = d[d["nivel"] == nivel]
        st.dataframe(d[d["variable"] == v], hide_index=True, width="stretch")
        st.caption("Una asimetría mayor que 1 indica una cola larga a la derecha (pocos valores muy grandes).")
    with t3:
        explica("Cada celda dice cuánto se parecen dos variables en las 52 provincias (correlación de Spearman): "
                "1 = suben juntas, -1 = una sube y la otra baja, 0 = sin relación.")
        c = leer("analysis/parquet/correlaciones_provincia.parquet")
        if "variable" in c.columns:
            c = c.set_index("variable")
        st.plotly_chart(px.imshow(c, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto",
                                  height=700), width="stretch")
        st.subheader("Pares ordenados por fuerza de la relación")
        st.caption("Con muchos pares, algunos saldrán 'significativos' por azar; interprétalos con cautela.")
        tabla_descarga(leer("analysis/parquet/correlaciones_pares.parquet"), "correlaciones_pares", 300)
        st.subheader("Compara dos variables")
        a = st.selectbox("Eje X", list(etiquetas), index=1 if len(etiquetas) > 1 else 0)
        b = st.selectbox("Eje Y", list(etiquetas), index=6 if len(etiquetas) > 6 else 0)
        st.plotly_chart(px.scatter(prov, x=etiquetas[a], y=etiquetas[b], hover_name="provincia",
                                   labels={etiquetas[a]: a, etiquetas[b]: b}), width="stretch")
    with t4:
        explica("Relación entre el clima y el sistema eléctrico a nivel nacional, día a día.")
        e = leer("analysis/parquet/energia_clima_diario.parquet")
        tr = leer("analysis/parquet/demanda_por_tramo_temperatura.parquet")
        st.subheader("La demanda tiene forma de U frente a la temperatura")
        st.caption("Días laborables: se gasta más con frío (calefacción) y con calor (refrigeración). Un CPD en zona cálida "
                   "añade demanda justo en los meses más tensos.")
        st.dataframe(tr, hide_index=True, width="stretch")
        numericas = [c for c in e.columns if e[c].dtype.kind in "fi"]
        x = st.selectbox("Eje X", numericas, index=0)
        y = st.selectbox("Eje Y", numericas, index=min(1, len(numericas) - 1))
        st.plotly_chart(px.scatter(e, x=x, y=y, opacity=0.5), width="stretch")
        tabla_descarga(leer("analysis/parquet/energia_clima_resumen.parquet"), "energia_clima_resumen", 280)
    with t5:
        explica("Compara las provincias que ya tienen algún centro de datos con las que no, para ver qué ha pesado hasta ahora.")
        tabla_descarga(leer("analysis/parquet/cpds_vs_variables.parquet"), "cpds_vs_variables", 300)
        n = st.selectbox("Variable", list(etiquetas), index=1 if len(etiquetas) > 1 else 0, key="cpdvar")
        p2 = prov.assign(grupo=prov["n_cpds_existentes"].gt(0).map({True: "Con CPD", False: "Sin CPD"}))
        st.plotly_chart(px.box(p2, x="grupo", y=etiquetas[n], points="all", hover_name="provincia"), width="stretch")
        st.caption("Pocas provincias tienen CPD, así que es un indicio y no una prueba.")
    with t6:
        explica("Ranking **de ejemplo** con cuatro factores (0 = peor, 1 = mejor): clima, suelo, conectividad y agua. Mueve los "
                "pesos para ver cómo cambia. **No es el modelo final**: faltan la energía, el riesgo regulatorio y los pesos "
                "reales (Fase 5).")
        r = leer("analysis/parquet/ranking_preliminar_provincias.parquet")
        factores = [c for c in ["f_clima", "f_suelo", "f_conectividad", "f_agua"] if c in r.columns]
        cols = st.columns(len(factores))
        w = {f: cols[i].slider(f[2:].capitalize(), 0, 10, 5) for i, f in enumerate(factores)}
        if sum(w.values()) == 0:
            st.warning("Pon algún peso mayor que 0.")
        else:
            num = sum(r[k].fillna(0) * v for k, v in w.items())
            den = sum(r[k].notna() * v for k, v in w.items())
            r = r.assign(indice=(num / den.where(den > 0)).round(3)).sort_values("indice", ascending=False).reset_index(drop=True)
            st.plotly_chart(px.bar(r.head(20), x="indice", y="provincia", orientation="h", height=600)
                            .update_yaxes(autorange="reversed"), width="stretch")
            tabla_descarga(r, "ranking_exploratorio")


def warehouse() -> None:
    st.header("🏛️ Data Warehouse")
    explica("El Data Warehouse es el 'archivador ordenado' donde están todos los datos unidos. Usa un esquema en "
            "estrella: tablas de **hechos** (las medidas, en naranja) rodeadas de tablas de **dimensiones** (el "
            "contexto: tiempo, provincia, municipio, en azul). Se enlazan con una clave, como un JOIN de SQL.")
    img = ROOT / "docs" / "img" / "star_schema.png"
    if img.exists():
        st.image(str(img), width="stretch")
    ficheros = sorted((WH / "parquet").glob("*.parquet"))
    nombre = st.selectbox("Tabla", [f.stem for f in ficheros])
    df = pd.read_parquet(WH / "parquet" / f"{nombre}.parquet")
    metricas([("Filas", f"{len(df):,}"), ("Columnas", df.shape[1]), ("Tipo", "Hechos" if nombre.startswith("fact") else
                                                                          "Dimensión" if nombre.startswith("dim") else "Analítica")])
    tabla_descarga(df.head(2000), nombre)
    st.subheader("Consulta SQL (solo lectura)")
    st.caption("Escribe una consulta SELECT sobre las tablas del warehouse. Ejemplo preparado: provincias más frías.")
    sql = st.text_area("SQL", """SELECT p.provincia, ROUND(AVG(c.temp_media),1) AS temp_media_c
FROM fact_clima_provincia_mes c JOIN dim_provincia p USING (provincia_key)
GROUP BY p.provincia ORDER BY temp_media_c LIMIT 10""", height=130)
    if st.button("Ejecutar"):
        if not sql.strip().lower().startswith("select"):
            st.error("Solo se permiten consultas SELECT.")
        else:
            try:
                con = duckdb.connect(str(WH / "cpd_dwh.duckdb"), read_only=True)
                st.dataframe(con.execute(sql).df(), width="stretch")
                con.close()
            except Exception as exc:  # muestra el error de SQL al usuario
                st.error(str(exc))


def calidad() -> None:
    st.header("✅ Calidad de los datos")
    explica("Cuántas filas tenía cada fichero original y cuántas quedaron tras limpiar, y qué % de valores están "
            "vacíos (nulos). Un nulo no es un error: a veces la fuente no tiene el dato.")
    inf = pd.read_csv(ROOT / "data" / "clean" / "informe_calidad.csv")
    tabla_descarga(inf, "informe_calidad", 600)
    st.plotly_chart(px.bar(inf.sort_values("pct_nulos", ascending=False), x="dataset", y="pct_nulos",
                           labels={"pct_nulos": "% nulos"}), width="stretch")
    st.subheader("Limitaciones conocidas")
    st.markdown("""
- Los ficheros del INE no traen código de municipio: se enlazaron por nombre a la tabla maestra (17 nombres repetidos quedan fuera).
- `Tasa_Desempleo_ine` **no** contiene desempleo (es población de 15+ por edad y estudios); hace falta otra fuente.
- Nivel de estudios solo para ~4.100 municipios; envejecimiento solo para la provincia de Valencia.
- Clima, suelo, telecom y agua están a nivel **provincia**; todos los municipios de una provincia comparten el valor.
- La demanda eléctrica provincial es una estimación con coeficientes, no un dato medido.
- Los embalses son una única foto (noviembre 2026), no una serie temporal.
- Los municipios no tienen coordenadas: aún no se calculan distancias a IXP ni a CPDs.""")


SECCIONES = {"🏠 Inicio": inicio, "⚡ Energía": energia, "🌡️ Clima": clima, "💧 Agua": agua, "👥 Demografía": demografia,
             "🏗️ Suelo": suelo, "📡 Telecomunicaciones": telecom, "🗺️ Municipios": municipios,
             "🔬 Análisis (Fase 4)": analisis, "🏛️ Data Warehouse": warehouse, "✅ Calidad de datos": calidad}

if __name__ == "__main__":
    st.sidebar.title("🗄️ CPD - Datos")
    seccion = st.sidebar.radio("Sección", list(SECCIONES))
    st.sidebar.caption("Proyecto 3 · Máster IA y Big Data")
    SECCIONES[seccion]()
