"""
Fase 5 · Paso 3 - Previsión de la demanda eléctrica a 10 años con Prophet (el único modelo entrenado para series).

Qué hace : 1) construye la serie diaria nacional de demanda (media de MW por día, 2020-2025);
           2) compara 4 modelos con validación temporal (origen móvil, 3 pruebas de 1 año: 2023, 2024 y 2025):
              repetir el mismo día del año anterior (línea base), Holt-Winters, SARIMAX con Fourier y Prophet;
              (y 3 valores de flexibilidad de la tendencia de Prophet);
           3) reentrena el mejor Prophet con todo el histórico y proyecta 2026-2035 con banda de incertidumbre;
           4) reparte la demanda nacional por provincia con los coeficientes del equipo.
           Se presenta como ESCENARIO (bajo/base/alto), no como predicción: con 6 años no se puede validar a 10.
Entrada  : data/warehouse/parquet/{fact_energia_horaria,fact_demanda_provincia_dia,dim_provincia}.parquet
           modelos/config_supuestos.toml (sección [demanda])
Salida   : data/analysis/{csv,parquet}/prevision_demanda_{backtest,anual,provincia_anual,diaria}.*
           data/models/prophet_demanda.json (modelo entrenado)
Ejecutar : .venv\\Scripts\\python.exe modelos/prevision_demanda.py
Requiere : pandas, numpy, pyarrow, prophet, statsmodels, holidays
"""
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from formulas_cpd import cargar_config

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse" / "parquet"
OUT = ROOT / "data" / "analysis"
MODELOS = ROOT / "data" / "models"


# ------------------------------------------------------------------------------------------------ datos
def serie_diaria() -> pd.DataFrame:
    """Demanda media diaria (MW) de España: media de las 24 horas. Los días con menos de 20 horas quedan vacíos.
    Los outliers marcados en la limpieza NO se quitan: son festivos/domingos de baja demanda reales (1 de enero...),
    y quitarlos borraría el efecto de los festivos que el modelo debe aprender."""
    h = pd.read_parquet(WH / "fact_energia_horaria.parquet", columns=["tiempo_key", "demanda_electrica_mw"])
    g = h.groupby("tiempo_key")["demanda_electrica_mw"].agg(["mean", "count"]).reset_index()
    g["ds"] = pd.to_datetime(g["tiempo_key"].astype(str), format="%Y%m%d")
    g["y"] = g["mean"].where(g["count"] >= 20)
    return g[["ds", "y"]]


def covid(ds: pd.Series) -> np.ndarray:
    """Variable 0/1 para el periodo de confinamiento (2020), para que no distorsione la tendencia."""
    c = cargar_config()["demanda"]
    return ((ds >= pd.Timestamp(c["covid_inicio"])) & (ds <= pd.Timestamp(c["covid_fin"]))).astype(float).to_numpy()


def _fourier(ds: pd.Series, k: int) -> np.ndarray:
    """Términos de Fourier anuales (la estacionalidad del año en forma de senos y cosenos)."""
    t = ds.dt.dayofyear.to_numpy() / 365.25
    return np.column_stack([f(2 * np.pi * j * t) for j in range(1, k + 1) for f in (np.sin, np.cos)])


def _exog(ds: pd.Series, k: int) -> np.ndarray:
    """Regresores para SARIMAX: Fourier anual + día de la semana (6 dummies) + confinamiento."""
    dow = pd.get_dummies(ds.dt.dayofweek).reindex(columns=range(1, 7), fill_value=0).to_numpy(float)
    return np.column_stack([_fourier(ds, k), dow, covid(ds)])


# ----------------------------------------------------------------------------------------------- modelos
VARIANTES = {   # de la más simple a la más flexible: cómo puede cambiar la tendencia
    "plana": {"growth": "flat"},                          # sin tendencia: solo estacionalidad y festivos
    "lineal": {"n_changepoints": 0},                      # una sola pendiente constante en todo el histórico
    "flex_0.01": {"changepoint_prior_scale": 0.01},       # tendencia que puede cambiar de pendiente (poco)
    "flex_0.05": {"changepoint_prior_scale": 0.05},
    "flex_0.2": {"changepoint_prior_scale": 0.2},
}


def prophet_nuevo(variante: str, muestras: int) -> Prophet:
    """Prophet con estacionalidad semanal y anual, festivos de España y variable de confinamiento."""
    m = Prophet(interval_width=cargar_config()["demanda"]["intervalo"], uncertainty_samples=muestras,
                daily_seasonality=False, **VARIANTES[variante])
    m.add_country_holidays(country_name="ES")
    m.add_regressor("covid")
    return m


def pred_prophet(train: pd.DataFrame, ds_test: pd.Series, variante: str) -> pd.DataFrame:
    """Entrena Prophet con `train` y predice las fechas `ds_test`. Devuelve yhat y su banda (lo, hi)."""
    c = cargar_config()["demanda"]
    d = train.dropna().assign(covid=lambda x: covid(x["ds"]))
    m = prophet_nuevo(variante, c["n_muestras_backtest"]); m.fit(d)
    f = pd.DataFrame({"ds": ds_test.to_numpy()}); f["covid"] = covid(f["ds"])
    p = m.predict(f)
    return pd.DataFrame({"yhat": p["yhat"].to_numpy(), "lo": p["yhat_lower"].to_numpy(), "hi": p["yhat_upper"].to_numpy()})


def pred_naive(train: pd.DataFrame, ds_test: pd.Series) -> pd.DataFrame:
    """Línea base: el valor de hace 364 días (mismo día de la semana del año anterior). Para horizontes >1 año repite el ciclo."""
    s = train.set_index("ds")["y"].interpolate()
    out = []
    for d in ds_test:
        ref = d - pd.Timedelta(days=364)
        while ref > s.index[-1]:
            ref -= pd.Timedelta(days=364)
        out.append(s.get(ref, np.nan))
    return pd.DataFrame({"yhat": out, "lo": np.nan, "hi": np.nan})


def pred_holtwinters(train: pd.DataFrame, ds_test: pd.Series) -> pd.DataFrame:
    """Holt-Winters aditivo con tendencia amortiguada y estacionalidad anual (365). No conoce festivos ni días de la semana."""
    y = train.set_index("ds")["y"].interpolate()
    r = ExponentialSmoothing(y.to_numpy(), trend="add", damped_trend=True, seasonal="add", seasonal_periods=365,
                             initialization_method="estimated").fit()
    return pd.DataFrame({"yhat": r.forecast(len(ds_test)), "lo": np.nan, "hi": np.nan})


def pred_sarimax(train: pd.DataFrame, ds_test: pd.Series) -> pd.DataFrame:
    """SARIMAX = errores ARIMA(1,0,1) + regresores de Fourier anual y día de la semana (regresión armónica dinámica)."""
    c = cargar_config()["demanda"]
    d = train.copy(); d["y"] = d["y"].interpolate()
    r = SARIMAX(d["y"].to_numpy() / 1e4, exog=_exog(d["ds"], c["fourier_k"]), order=(1, 0, 1), trend="c").fit(disp=False, maxiter=200)
    f = r.get_forecast(len(ds_test), exog=_exog(pd.Series(ds_test.to_numpy()), c["fourier_k"]))
    ci = f.conf_int(alpha=1 - c["intervalo"])
    return pd.DataFrame({"yhat": f.predicted_mean * 1e4, "lo": ci[:, 0] * 1e4, "hi": ci[:, 1] * 1e4})


# --------------------------------------------------------------------------------------------- métricas
def metricas(y: np.ndarray, p: pd.DataFrame, escala: float) -> dict:
    """MAE, RMSE, MAPE, MASE (escala = MAE de la línea base 'año anterior' en el entrenamiento) y cobertura del intervalo."""
    ok = ~np.isnan(y) & ~np.isnan(p["yhat"].to_numpy())
    e = y[ok] - p["yhat"].to_numpy()[ok]
    cob = np.nan
    if p["lo"].notna().any():
        cob = float(np.mean((y[ok] >= p["lo"].to_numpy()[ok]) & (y[ok] <= p["hi"].to_numpy()[ok])))
    return {"MAE_MW": float(np.mean(np.abs(e))), "RMSE_MW": float(np.sqrt(np.mean(e ** 2))),
            "MAPE_pct": float(100 * np.mean(np.abs(e) / y[ok])), "MASE": float(np.mean(np.abs(e)) / escala),
            "cobertura_intervalo": cob, "dias_evaluados": int(ok.sum())}


def escala_naive(train: pd.DataFrame) -> float:
    """MAE de la línea base 'año anterior' dentro del entrenamiento: sirve de unidad para el MASE."""
    s = train.set_index("ds")["y"]
    d = (s - s.shift(364)).abs().dropna()
    return float(d.mean())


def backtest(serie: pd.DataFrame) -> pd.DataFrame:
    """Origen móvil: para cada año de prueba se entrena con todo lo anterior y se predice el año entero (horizonte 365 días)."""
    c = cargar_config()["demanda"]
    filas = []
    for anio in c["anios_prueba"]:
        train = serie[serie["ds"] < f"{anio}-01-01"]
        test = serie[(serie["ds"] >= f"{anio}-01-01") & (serie["ds"] <= f"{anio}-12-31")]
        esc = escala_naive(train)
        modelos = {"Año anterior (línea base)": lambda: pred_naive(train, test["ds"]),
                   "Holt-Winters": lambda: pred_holtwinters(train, test["ds"]),
                   "SARIMAX + Fourier": lambda: pred_sarimax(train, test["ds"])}
        for v in VARIANTES:
            modelos[f"Prophet ({v})"] = (lambda v=v: pred_prophet(train, test["ds"], v))
        for nombre, fn in modelos.items():
            filas.append({"modelo": nombre, "anio_prueba": anio, **metricas(test["y"].to_numpy(), fn(), esc)})
        print(f"  prueba {anio} hecha ({len(train)} días de entrenamiento)")
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------------------------- proyección
def proyectar(serie: pd.DataFrame, variante: str) -> tuple[pd.DataFrame, pd.DataFrame, Prophet]:
    """Reentrena con todo el histórico y proyecta 2026-2035. ESCENARIOS: el base es la trayectoria del Prophet elegido;
    bajo y alto aplican a ese base un crecimiento anual de la config ([SUPUESTO]), porque con 6 años de histórico sin
    tendencia demostrable la incertidumbre a 10 años no se puede sacar de los datos. Se añade, como referencia, la
    trayectoria de un Prophet flexible (extrapola el repunte de 2025)."""
    c = cargar_config()["demanda"]
    d = serie.dropna().assign(covid=lambda x: covid(x["ds"]))
    m = prophet_nuevo(variante, c["n_muestras_proyeccion"]); m.fit(d)
    ini = pd.Timestamp(f"{c['anio_inicio']}-01-01")
    fin = pd.Timestamp(f"{c['anio_inicio'] + c['horizonte_anios'] - 1}-12-31")
    futuro = pd.DataFrame({"ds": pd.date_range(serie["ds"].min(), fin)}); futuro["covid"] = covid(futuro["ds"])
    pred = m.predict(futuro)
    futuro["anio"] = futuro["ds"].dt.year
    futuro["yhat"] = pred["yhat"].to_numpy()
    ref = prophet_nuevo("flex_0.01", 50); ref.fit(d)
    futuro["ref"] = ref.predict(futuro[["ds", "covid"]])["yhat"].to_numpy()
    filas = []
    for anio in range(ini.year, fin.year + 1):
        g = futuro[futuro["anio"] == anio]
        t = anio - (ini.year - 1)                                         # años de crecimiento acumulado
        base = g["yhat"].sum() * 24 / 1e6
        filas.append({"anio": anio, "twh_bajo": base * (1 + c["crecimiento_bajo_pct"] / 100) ** t, "twh_base": base,
                      "twh_alto": base * (1 + c["crecimiento_alto_pct"] / 100) ** t,
                      "twh_ref_prophet_flexible": g["ref"].sum() * 24 / 1e6, "mw_medio_base": g["yhat"].mean()})
    anual = pd.DataFrame(filas)
    hist = serie.dropna().assign(anio=lambda x: x["ds"].dt.year).groupby("anio")["y"].mean() * 8760 / 1e6
    anual["twh_hist_2025"] = hist.iloc[-1]
    diaria = pred.loc[pred["ds"] >= ini, ["ds", "yhat", "yhat_lower", "yhat_upper"]].rename(
        columns={"yhat": "demanda_base_mw", "yhat_lower": "ruido_bajo_mw", "yhat_upper": "ruido_alto_mw"})
    return diaria, anual, m


def tendencia_historica(serie: pd.DataFrame) -> dict:
    """¿Hay tendencia en la demanda anual 2020-2025? Pendiente de Theil-Sen y p-valor de Mann-Kendall (n = 6)."""
    from scipy.stats import kendalltau, theilslopes
    a = serie.dropna().assign(anio=lambda x: x["ds"].dt.year).groupby("anio")["y"].mean()
    pend = theilslopes(a.to_numpy(), a.index.to_numpy(float))[0]
    return {"pendiente_mw_por_anio": float(pend), "pendiente_pct_anual": float(100 * pend / a.mean()),
            "p_valor_mann_kendall": float(kendalltau(a.index.to_numpy(float), a.to_numpy())[1]), "n_anios": int(len(a))}


def reparto_provincial(anual: pd.DataFrame) -> pd.DataFrame:
    """Demanda provincial prevista = demanda nacional prevista x coeficiente de la provincia (fijo: son del equipo)."""
    f = pd.read_parquet(WH / "fact_demanda_provincia_dia.parquet", columns=["provincia_key", "coeficiente"])
    coef = f.groupby("provincia_key")["coeficiente"].first().reset_index()
    prov = pd.read_parquet(WH / "dim_provincia.parquet")[["provincia_key", "provincia"]]
    coef = coef.merge(prov, on="provincia_key")
    a = anual.assign(_k=1).merge(coef.assign(_k=1), on="_k").drop(columns="_k")
    for q in ("bajo", "base", "alto"):
        a[f"demanda_{q}_mwh"] = a[f"twh_{q}"] * 1e6 * a["coeficiente"]
    return a[["provincia_key", "provincia", "anio", "coeficiente", "demanda_bajo_mwh", "demanda_base_mwh", "demanda_alto_mwh"]]


def elegir_variante(res: pd.DataFrame) -> str:
    """Criterio de parsimonia: de entre los Prophet, la variante MÁS SIMPLE cuyo MAE esté a menos de `tolerancia` del mejor.
    A un horizonte de 10 años, una tendencia flexible extrapola el último movimiento; si no mejora claramente, no se usa."""
    tol = cargar_config()["demanda"]["tolerancia_parsimonia"]
    pr = res[res.index.str.startswith("Prophet")]
    mejor = pr["MAE_MW"].min()
    for v in VARIANTES:                                   # orden de simple a flexible
        if pr.loc[f"Prophet ({v})", "MAE_MW"] <= mejor * (1 + tol):
            return v


def guardar(nombre: str, df: pd.DataFrame) -> None:
    for fmt in ("parquet", "csv"):
        (OUT / fmt).mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "parquet" / f"{nombre}.parquet", index=False)
    df.to_csv(OUT / "csv" / f"{nombre}.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    serie = serie_diaria()
    print(f"Serie diaria: {len(serie)} días, {int(serie['y'].isna().sum())} vacíos")
    print("Validación temporal (puede tardar unos minutos)...")
    bt = backtest(serie)
    guardar("prevision_demanda_backtest", bt)
    res = bt.groupby("modelo")[["MAE_MW", "RMSE_MW", "MAPE_pct", "MASE", "cobertura_intervalo"]].mean().sort_values("MAE_MW")
    print(res.round(3).to_string())
    th = tendencia_historica(serie)
    print("Tendencia histórica de la demanda anual:", {k: round(v, 4) for k, v in th.items()})
    variante = elegir_variante(res)
    print(f"Variante de Prophet elegida: {variante}")
    diaria, anual, m = proyectar(serie, variante)
    guardar("prevision_demanda_diaria", diaria)
    guardar("prevision_demanda_anual", anual)
    guardar("prevision_demanda_provincia_anual", reparto_provincial(anual))
    MODELOS.mkdir(parents=True, exist_ok=True)
    (MODELOS / "prophet_demanda.json").write_text(model_to_json(m), encoding="utf-8")
    json.dump({"variante": variante, "tendencia_historica": th, "entrenado_con": [str(serie['ds'].min().date()), str(serie['ds'].max().date())]},
              open(MODELOS / "prophet_demanda_meta.json", "w"), indent=2)
    print(anual.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
