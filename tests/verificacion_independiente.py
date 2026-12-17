"""
Verificación INDEPENDIENTE de las cifras que da el asistente (Fase 5 · pruebas de la web).

Idea: si el chat y el motor del proyecto calculan con el mismo código, comparar uno con otro no demuestra nada. Por eso aquí se
vuelven a calcular las cifras POR OTRO CAMINO:
  - los datos de entrada se leen con SQL directamente de las tablas de hechos del Data Warehouse (DuckDB), no de la tabla analítica
    ni de las funciones de `modelos/`;
  - las fórmulas (energía, agua, coste, VAN, ROI) se reescriben a mano en Python puro, sin pandas ni numpy;
  - el ranking TOPSIS se reimplementa desde su definición (recorte de extremos, normalización 0-1, distancias al ideal);
  - el Monte Carlo usa otro generador aleatorio (`random`, no `numpy`) y otra semilla: no puede dar el mismo número, pero debe dar
    una probabilidad parecida.
Lo único que se comparte son los SUPUESTOS (`modelos/config_supuestos.toml`), porque son decisiones, no cálculos.

Qué NO demuestra: que los supuestos sean realistas (eso es una decisión del equipo) ni que el método TOPSIS sea el mejor posible;
solo que el código implementa bien lo que dice el informe.
Se usa desde tests/casos_chat.py y tests/test_chat_verificado.py.
"""
import math
import random
import tomllib
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DWH = ROOT / "data" / "warehouse" / "cpd_dwh.duckdb"
ANALISIS = ROOT / "data" / "analysis" / "parquet"
with open(ROOT / "modelos" / "config_supuestos.toml", "rb") as _f:
    CFG = tomllib.load(_f)                                     # los supuestos son el único insumo compartido

_con = duckdb.connect(str(DWH), read_only=True)


def sql(consulta: str, *params) -> list[tuple]:
    """Ejecuta una consulta SQL sobre el Data Warehouse y devuelve las filas como tuplas."""
    return _con.execute(consulta, list(params)).fetchall()


# ---------------------------------------------------------------------------------------- datos desde las tablas de hechos
def demanda_anual_mwh(provincia: str, anio: int = 2025) -> float:
    """Suma de la demanda diaria de la provincia en `anio` (tabla fact_demanda_provincia_dia)."""
    return sql("""SELECT SUM(d.demanda_provincia_mwh) FROM fact_demanda_provincia_dia d JOIN dim_provincia p USING (provincia_key)
                  WHERE p.provincia = ? AND d.tiempo_key BETWEEN ? AND ?""", provincia, anio * 10000 + 101, anio * 10000 + 1231)[0][0]


def demanda_nacional_mwh(anio: int = 2025) -> float:
    """Suma de la demanda de TODAS las provincias en `anio`."""
    return sql("SELECT SUM(demanda_provincia_mwh) FROM fact_demanda_provincia_dia WHERE tiempo_key BETWEEN ? AND ?",
               anio * 10000 + 101, anio * 10000 + 1231)[0][0]


def temperatura_media_c(provincia: str) -> float:
    """Media de las temperaturas medias mensuales 2020-2025 de la provincia (tabla fact_clima_provincia_mes)."""
    return sql("""SELECT AVG(c.temp_media) FROM fact_clima_provincia_mes c JOIN dim_provincia p USING (provincia_key)
                  WHERE p.provincia = ?""", provincia)[0][0]


def embalses(provincia: str) -> dict:
    """Volumen embalsado (hm3), % de llenado y anomalía frente a la media de 10 años (tabla fact_agua_provincia)."""
    v, pct, anom = sql("""SELECT a.volumen_hm3, a.pct_llenado, a.anomalia_pct FROM fact_agua_provincia a JOIN dim_provincia p USING (provincia_key)
                          WHERE p.provincia = ?""", provincia)[0]
    return {"volumen_hm3": v, "pct_llenado": pct, "anomalia_pct": anom}


def riesgo_agua(presion_pct: float, llenado_pct: float, anomalia_pct: float) -> str:
    """Bajo / Medio / Alto: nivel por la presión sobre los embalses (umbrales 0,1 % y 1 %) y +1 si los embalses están bajos o en sequía."""
    c = CFG["agua"]
    nivel = 0 if presion_pct < c["presion_baja_pct"] else (1 if presion_pct <= c["presion_alta_pct"] else 2)
    def hay(x):                                           # un dato vacío (None o NaN) no agrava el riesgo
        return x is not None and not math.isnan(x)
    if (hay(llenado_pct) and llenado_pct < c["llenado_critico_pct"]) or (hay(anomalia_pct) and anomalia_pct < c["anomalia_critica_pct"]):
        nivel += 1
    return ["Bajo", "Medio", "Alto"][min(2, nivel)]


def riesgo_energia(cuota_pct: float) -> str:
    """Viable (<2 %), Atención (2-5 %) o Alto impacto (>5 %) según el peso del CPD sobre la demanda de la provincia."""
    e = CFG["energia"]
    return "Viable" if cuota_pct < e["umbral_cuota_viable_pct"] else ("Atención" if cuota_pct <= e["umbral_cuota_alto_pct"] else "Alto impacto")


def precio_base_eur_mwh() -> float:
    """Escenario de precio 'base' = mediana de los precios medios anuales 2020-2025 (tabla fact_energia_horaria)."""
    medias = sorted(r[0] for r in sql("SELECT AVG(precio_energia_eur_mwh) FROM fact_energia_horaria GROUP BY tiempo_key // 10000"))
    return _cuantil(medias, 0.5)


def precio_alto_eur_mwh() -> float:
    """Escenario 'alto' = percentil 75 de los precios medios anuales."""
    medias = sorted(r[0] for r in sql("SELECT AVG(precio_energia_eur_mwh) FROM fact_energia_horaria GROUP BY tiempo_key // 10000"))
    return _cuantil(medias, 0.75)


def municipio(nombre: str) -> tuple[str, str]:
    """(municipio, provincia) del INE para un nombre exacto (tabla dim_municipio)."""
    return sql("""SELECT m.municipio, p.provincia FROM dim_municipio m JOIN dim_provincia p USING (provincia_key)
                  WHERE m.municipio = ?""", nombre)[0]


# ------------------------------------------------------------------------------------------------------ fórmulas a mano
def _cuantil(xs: list[float], q: float) -> float:
    """Cuantil con interpolación lineal (equivale al percentil por defecto de numpy)."""
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    i = int(math.floor(k))
    j = min(i + 1, len(xs) - 1)
    return xs[i] + (xs[j] - xs[i]) * (k - i)


def pue_efectivo(pue: float, temp_c: float) -> float:
    """PUE ajustado al clima: +0,02 por cada °C de temperatura media sobre 15 °C."""
    return pue + CFG["energia"]["pue_penalizacion_por_grado"] * max(0.0, temp_c - CFG["energia"]["temp_referencia_c"])


def consumo_mwh(mw: float, pue_ef: float) -> float:
    """Consumo anual = MW x PUE x 8.760 h x factor de carga."""
    return mw * pue_ef * CFG["energia"]["horas_anio"] * CFG["energia"]["factor_carga"]


def agua_m3(mw: float, wue: float) -> float:
    """Agua anual (m3) = WUE (L/kWh) x kWh de la parte TI / 1.000."""
    return wue * mw * 1000 * CFG["energia"]["horas_anio"] * CFG["energia"]["factor_carga"] / 1000


def wue(refrigeracion: str) -> float:
    return CFG["agua"][f"wue_{refrigeracion}"]


def opex(consumo: float, precio: float, agua: float, personal: int, inversion: float) -> dict:
    """Coste anual de funcionamiento: energía + agua + personal + mantenimiento."""
    e = CFG["economico"]
    partes = {"energia": consumo * precio, "agua": agua * e["tarifa_agua_eur_m3"], "personal": personal * e["coste_personal_eur_anio"],
              "mantenimiento": inversion * e["mantenimiento_pct_capex"]}
    partes["total"] = sum(partes.values())
    return partes


def flujos(mw: float, opex_total: float, vida: int, ocupacion: float | None = None, tarifa: float | None = None) -> list[float]:
    """Flujo de caja de cada año: ingresos (kW x ocupación x tarifa x 12, con rampa de 3 años) menos coste anual."""
    e = CFG["economico"]
    ocup = e["ocupacion_objetivo"] if ocupacion is None else ocupacion
    tar = e["tarifa_eur_kw_mes"] if tarifa is None else tarifa
    rampa = e["rampa_ocupacion_anios"]
    return [mw * 1000 * ocup * min(1.0, a / rampa) * tar * 12 - opex_total for a in range(1, vida + 1)]


def van(fl: list[float], inversion: float, tasa: float | None = None) -> float:
    r = CFG["economico"]["tasa_descuento"] if tasa is None else tasa
    return -inversion + sum(x / (1 + r) ** (t + 1) for t, x in enumerate(fl))


def roi(fl: list[float], inversion: float) -> float:
    return (sum(fl) - inversion) / inversion


def economia(mw: float, pue: float, provincia: str, refrigeracion: str, inversion: float, personal: int, vida: int,
             precio: float | None = None) -> dict:
    """Todas las cifras económicas y de recursos de un CPD en una provincia, calculadas por el camino independiente."""
    t = temperatura_media_c(provincia)
    pue_ef = pue_efectivo(pue, t)
    c = consumo_mwh(mw, pue_ef)
    a = agua_m3(mw, wue(refrigeracion))
    precio = precio_base_eur_mwh() if precio is None else precio
    op = opex(c, precio, a, personal, inversion)
    fl = flujos(mw, op["total"], vida)
    dem = demanda_anual_mwh(provincia)
    emb = embalses(provincia)
    return {"temp_c": t, "pue_efectivo": pue_ef, "consumo_mwh": c, "consumo_millones_kwh": c / 1000, "demanda_mwh": dem,
            "cuota_pct": 100 * c / dem, "agua_m3": a, "litros_dia": a * 1000 / 365, "presion_agua_pct": 100 * a / (emb["volumen_hm3"] * 1e6),
            "precio": precio, "opex": op, "roi": roi(fl, inversion), "van": van(fl, inversion), "emisiones_t": c * CFG["emisiones"]["factor_emision_t_mwh"],
            "hogares": c * 1000 / CFG["simulador"]["kwh_hogar_anio"], "personas_agua": a * 1000 / 365 / CFG["simulador"]["litros_persona_dia"]}


def monte_carlo(mw: float, pue: float, provincia: str, refrigeracion: str, inversion: float, personal: int, vida: int,
                n: int = 4000, semilla: int = 2026) -> dict:
    """Monte Carlo propio (módulo `random`, otra semilla): probabilidad de VAN > 0 y ROI mediano. Debe parecerse a la del proyecto, no ser igual."""
    rnd = random.Random(semilla)
    mc, e = CFG["monte_carlo"], CFG["economico"]
    precios = [r[0] for r in sql("SELECT AVG(precio_energia_eur_mwh) FROM fact_energia_horaria GROUP BY tiempo_key // 10000")]
    pue0 = pue_efectivo(pue, temperatura_media_c(provincia))
    a = agua_m3(mw, wue(refrigeracion))
    positivos, rois = 0, []
    for _ in range(n):
        precio = rnd.choice(precios) * rnd.uniform(0.9, 1.1)
        p = rnd.triangular(pue0 - mc["pue_variacion"], pue0 + mc["pue_variacion"], pue0)
        ocup = rnd.triangular(mc["ocupacion_min"], mc["ocupacion_max"], e["ocupacion_objetivo"])
        tarifa = e["tarifa_eur_kw_mes"] * rnd.uniform(1 - mc["tarifa_variacion_pct"], 1 + mc["tarifa_variacion_pct"])
        op = opex(consumo_mwh(mw, p), precio, a, personal, inversion)["total"]
        fl = flujos(mw, op, vida, ocup, tarifa)
        positivos += van(fl, inversion) > 0
        rois.append(roi(fl, inversion))
    return {"prob_van_positivo": positivos / n, "roi_p50": _cuantil(rois, 0.5)}


# ------------------------------------------------------------------------------------------------------- TOPSIS propio
CRITERIOS = ["energia", "clima", "conectividad", "agua", "suelo", "talento"]
NIVEL = {"energia": [("cuota", False)], "clima": [("temp", False), ("calor", False)], "conectividad": [("ftth", True)],
         "agua": [("presion", False), ("llenado", True)], "suelo": [("suelo", False)], "talento": [("estudios", True)]}
TENDENCIA = {"clima": [("temp_media_c", False), ("dias_calor_extremo", False)], "conectividad": [("penetracion_ftth_pct", True)],
             "suelo": [("precio_suelo_eur_m2", False)], "talento": [("pct_estudios_superiores", True)]}


def _provincias_con_datos() -> list[dict]:
    """Las provincias con los 8 datos necesarios (las mismas 45 que usa el ranking), leídas por SQL."""
    filas = sql("""SELECT a.provincia_key, a.provincia, a.temp_media_c, a.dias_calor_extremo_por_estacion_anio, a.precio_suelo_eur_m2,
                          a.ftth_por_1000_hab, a.embalses_pct_llenado, a.demanda_2025_mwh, g.volumen_hm3, a.pct_estudios_superiores_prov_2024
                   FROM analytic_provincia_features a JOIN fact_agua_provincia g USING (provincia_key)""")
    claves = ["key", "provincia", "temp", "calor", "suelo", "ftth", "llenado", "demanda", "volumen", "estudios"]
    ps = [dict(zip(claves, f)) for f in filas]
    ps = [p for p in ps if all(p[k] is not None and not (isinstance(p[k], float) and math.isnan(p[k])) for k in claves[2:])]
    tend = {}
    for key, var, pend, fiab in sql(f"SELECT provincia_key, variable, pendiente_rel_pct_anual, fiabilidad FROM '{(ANALISIS / 'tendencias_provincia.parquet').as_posix()}'"):
        if fiab in ("significativa", "orientativa (pocos puntos)") and pend is not None and not math.isnan(pend):
            tend[(key, var)] = pend                              # una tendencia no fiable se queda sin valor (nota neutra)
    for p in ps:
        for _, vars_ in TENDENCIA.items():
            for v, _m in vars_:
                p[f"t_{v}"] = tend.get((p["key"], v))
    return ps


def _normalizar(valores: list, mayor_mejor: bool) -> list:
    """Recorta al percentil 5-95, escala a 0-1 y da la vuelta si menor es mejor. Los vacíos (None) se quedan vacíos."""
    w = CFG["ranking"]["winsor_pct"]
    pres = [v for v in valores if v is not None]
    if not pres:
        return [None] * len(valores)
    lo, hi = _cuantil(pres, w / 100), _cuantil(pres, 1 - w / 100)
    z = [None if v is None else (0.5 if hi <= lo else (min(max(v, lo), hi) - lo) / (hi - lo)) for v in valores]
    return z if mayor_mejor else [None if x is None else 1 - x for x in z]


def pesos_cpd(mw: float, pue: float, refrigeracion: str, trafico_pico_gbps: float = 0) -> dict:
    """Pesos del ranking para este CPD: los de partida, ajustados según refrigeración, PUE, potencia y tráfico, y renormalizados a 100."""
    cfg = CFG["ranking"]
    w, aj = dict(cfg["pesos"]), cfg["ajustes"]
    w["agua"] *= aj.get(f"agua_{refrigeracion}", 1.0)
    if pue < aj["clima_si_pue_menor_de"]:
        w["clima"] *= aj["clima_multiplicador"]
    if mw > aj["energia_si_potencia_mayor_de_mw"]:
        w["energia"] *= aj["energia_multiplicador"]
    if trafico_pico_gbps > aj["conectividad_si_trafico_pico_gbps_mayor_de"]:
        w["conectividad"] *= aj["conectividad_multiplicador"]
    tot = sum(w.values())
    return {k: 100 * v / tot for k, v in w.items()}


def ranking_independiente(mw: float, pue: float, refrigeracion: str, trafico_pico_gbps: float = 0) -> list[tuple[str, float]]:
    """Ranking TOPSIS reimplementado desde cero: [(provincia, nota 0-100)] de mejor a peor."""
    ps = _provincias_con_datos()
    w_ag = wue(refrigeracion)
    for p in ps:
        c = consumo_mwh(mw, pue_efectivo(pue, p["temp"]))
        p["cuota"] = 100 * c / p["demanda"]
        p["presion"] = 100 * agua_m3(mw, w_ag) / (p["volumen"] * 1e6)
    wt = CFG["ranking"]["peso_tendencia"]
    notas = {c: [] for c in CRITERIOS}
    for c in CRITERIOS:
        niveles = [_normalizar([p[v] for p in ps], mm) for v, mm in NIVEL[c]]
        nivel = [sum(col[i] for col in niveles) / len(niveles) for i in range(len(ps))]
        if c in TENDENCIA:
            tends = [_normalizar([p[f"t_{v}"] for p in ps], mm) for v, mm in TENDENCIA[c]]
            tend = [sum(0.5 if col[i] is None else col[i] for col in tends) / len(tends) for i in range(len(ps))]
            notas[c] = [(1 - wt) * nivel[i] + wt * tend[i] for i in range(len(ps))]
        else:
            notas[c] = nivel
    pesos = pesos_cpd(mw, pue, refrigeracion, trafico_pico_gbps)
    suma = sum(pesos.values())
    v = [[notas[c][i] * pesos[c] / suma for c in CRITERIOS] for i in range(len(ps))]
    mejor = [max(fila[j] for fila in v) for j in range(len(CRITERIOS))]
    peor = [min(fila[j] for fila in v) for j in range(len(CRITERIOS))]
    resultado = []
    for p, fila in zip(ps, v):
        dp = math.sqrt(sum((x - m) ** 2 for x, m in zip(fila, mejor)))
        dm = math.sqrt(sum((x - m) ** 2 for x, m in zip(fila, peor)))
        resultado.append((p["provincia"], 100 * dm / (dp + dm)))
    return sorted(resultado, key=lambda x: -x[1])


def prevision_2026_2035_twh(provincia: str, anio: int, escenario: str = "base") -> float:
    """Demanda prevista de la provincia = previsión nacional (Prophet) x cuota de la provincia en la demanda de 2025, en TWh."""
    nacional = sql(f"SELECT twh_{escenario} FROM '{(ANALISIS / 'prevision_demanda_anual.parquet').as_posix()}' WHERE anio = ?", anio)[0][0]
    return nacional * demanda_anual_mwh(provincia) / demanda_nacional_mwh()
