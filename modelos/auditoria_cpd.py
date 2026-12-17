"""
Fase 5 · Paso 5 - Control del ranking: ¿qué variables distinguen a las provincias que YA tienen CPD?

Qué hace : entrena modelos de clasificación sobre las 52 provincias (14 con CPD, 38 sin) y los compara con validación
           leave-one-out (se quita una provincia, se entrena con las 51 restantes y se predice la quitada):
           regresión logística -> Random Forest -> XGBoost (de simple a complejo; se elige el más simple que no sea
           claramente peor). Después compara la importancia que da el modelo a cada bloque de variables con los pesos
           que elegimos en el multicriterio, y con la nota TOPSIS. NO decide el ranking: lo audita.
           Métricas: PR-AUC y ROC-AUC (no accuracy: diciendo «ninguna provincia tiene CPD» se acierta el 73 %).
Entrada  : data/warehouse/parquet/analytic_provincia_features.parquet, data/analysis/parquet/ranking_provincias.parquet,
           modelos/config_supuestos.toml (sección [auditoria] y [ranking.pesos])
Salida   : data/analysis/{csv,parquet}/auditoria_cpd_{metricas,importancias,probabilidades,resumen}.*
           data/models/auditoria_cpd_modelo.joblib (modelo elegido, entrenado con las 52 provincias)
Ejecutar : .venv\\Scripts\\python.exe modelos/auditoria_cpd.py
Requiere : pandas, numpy, scikit-learn, xgboost, scipy, joblib
Límites  : solo 14 positivos y los CPDs actuales siguen a la población, no a lo ideal: es un INDICIO, no una prueba.
"""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import DMatrix, XGBClassifier

from formulas_cpd import cargar_config

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
WH = ROOT / "data" / "warehouse" / "parquet"
OUT = ROOT / "data" / "analysis"
MODELOS = ROOT / "data" / "models"

# Bloque del multicriterio al que pertenece cada variable (para comparar importancias con los pesos)
BLOQUE = {"poblacion_2025": "energia", "demanda_2025_mwh": "energia", "demanda_mwh_por_habitante": "energia",
          "temp_media_c": "clima", "temp_max_c": "clima", "hum_media_pct": "clima", "viento_medio_ms": "clima",
          "dias_calor_extremo_por_estacion_anio": "clima",
          "lineas_ftth": "conectividad", "penetracion_ftth_pct": "conectividad", "ftth_por_1000_hab": "conectividad",
          "estaciones_5g": "conectividad", "embalses_pct_llenado": "agua", "embalses_anomalia_pct": "agua",
          "precio_suelo_eur_m2": "suelo", "pct_estudios_superiores_prov_2024": "talento",
          "crecimiento_poblacion_2021_2025_pct": "sin criterio", "tasa_paro_pct_2025": "sin criterio",
          "tasa_actividad_pct_2025": "sin criterio", "indice_envejecimiento_2025": "sin criterio"}


# ------------------------------------------------------------------------------------------------ datos
def cargar() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """X (variables, con huecos tal cual), y (1 = la provincia ya tiene CPD) y la tabla original (nombres)."""
    a = pd.read_parquet(WH / "analytic_provincia_features.parquet")
    cfg = cargar_config()["auditoria"]
    y = (a["n_cpds_existentes"] > 0).astype(int)
    X = a.drop(columns=["provincia_key", "provincia", "ccaa"] + cfg["excluidas"])
    assert set(X.columns) == set(BLOQUE), f"variables sin bloque: {set(X.columns) ^ set(BLOQUE)}"
    return X, y, a


def modelos() -> dict:
    """Los tres candidatos, de más simple a más complejo. Todos con parámetros prudentes (pocas filas)."""
    c = cargar_config()["auditoria"]
    return {
        "Regresión logística": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                              LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000)),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=c["rf_arboles"], min_samples_leaf=c["rf_min_hoja"],
                                                              class_weight="balanced", random_state=c["semilla"], n_jobs=1)),
        "XGBoost": XGBClassifier(n_estimators=c["xgb_arboles"], max_depth=c["xgb_profundidad"], learning_rate=c["xgb_tasa"],
                                 subsample=0.8, colsample_bytree=0.8, scale_pos_weight=38 / 14, random_state=c["semilla"],
                                 eval_metric="logloss", verbosity=0, n_jobs=1),
    }


# ------------------------------------------------------------------------------------------- validación
def leave_one_out(modelo, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Probabilidad «se parece a las provincias con CPD» de cada provincia, predicha por un modelo que NO la ha visto."""
    p = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = clone(modelo)
        m.fit(X.iloc[tr], y.iloc[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return p


def metricas(y: pd.Series, p: np.ndarray, nombre: str) -> dict:
    """PR-AUC, ROC-AUC y acierto entre las 14 primeras (precision@14 = recall@14 porque hay 14 positivos)."""
    k = int(y.sum())
    top = np.argsort(-p)[:k]
    return {"modelo": nombre, "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "aciertos_en_las_14_primeras": int(y.to_numpy()[top].sum()), "n_positivos": k, "n": len(y)}


def intervalo_bootstrap(y: pd.Series, p: np.ndarray, n: int = 1000, semilla: int = 42) -> dict:
    """Intervalo del 90 % del PR-AUC y ROC-AUC remuestreando provincias (con 14 positivos el azar pesa mucho)."""
    rng = np.random.default_rng(semilla)
    pr, ro = [], []
    yy = y.to_numpy()
    for _ in range(n):
        i = rng.integers(0, len(yy), len(yy))
        if yy[i].sum() in (0, len(i)):
            continue
        pr.append(average_precision_score(yy[i], p[i])); ro.append(roc_auc_score(yy[i], p[i]))
    return {"pr_auc_p5": float(np.percentile(pr, 5)), "pr_auc_p95": float(np.percentile(pr, 95)),
            "roc_auc_p5": float(np.percentile(ro, 5)), "roc_auc_p95": float(np.percentile(ro, 95))}


def elegir(res: pd.DataFrame) -> str:
    """Parsimonia: el modelo MÁS SIMPLE cuyo PR-AUC esté a menos de `tolerancia` del mejor."""
    tol = cargar_config()["auditoria"]["tolerancia_pr_auc"]
    cand = res[res["modelo"].isin(list(modelos()))]
    mejor = cand["pr_auc"].max()
    for nombre in modelos():
        if cand.loc[cand["modelo"] == nombre, "pr_auc"].iloc[0] >= mejor - tol:
            return nombre


# ---------------------------------------------------------------------------------------- importancias
def importancia_permutacion(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Importancia por permutación del Random Forest EVALUADA EN DATOS NO VISTOS (validación cruzada repetida):
    cuánto empeora el ROC-AUC al barajar una variable. Más fiable que la importancia calculada con los datos de entrenamiento."""
    c = cargar_config()["auditoria"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=c["n_repeticiones_cv"], random_state=c["semilla"])
    imp = np.zeros(X.shape[1]); n = 0
    for tr, te in cv.split(X, y):
        m = clone(modelos()["Random Forest"]); m.set_params(randomforestclassifier__n_estimators=150)   # más ligero: son muchas repeticiones
        m.fit(X.iloc[tr], y.iloc[tr])
        r = permutation_importance(m, X.iloc[te], y.iloc[te], scoring="roc_auc", n_repeats=5, random_state=c["semilla"])
        imp += r.importances_mean; n += 1
    return pd.Series(imp / n, index=X.columns).clip(lower=0)      # importancias negativas = ruido -> 0


def importancia_shap_xgb(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Valores SHAP de XGBoost (contribución de cada variable a cada predicción, calculada por el propio XGBoost):
    media del valor absoluto. Es DESCRIPTIVA (modelo entrenado con las 52 provincias)."""
    m = modelos()["XGBoost"]; m.fit(X, y)
    contrib = m.get_booster().predict(DMatrix(X), pred_contribs=True)[:, :-1]
    return pd.Series(np.abs(contrib).mean(axis=0), index=X.columns)


def por_bloque(imp: pd.Series) -> pd.Series:
    """Suma la importancia de las variables de cada bloque del multicriterio y la pasa a % del total."""
    g = imp.groupby(imp.index.map(BLOQUE)).sum()
    return 100 * g / g.sum()


def guardar(nombre: str, df: pd.DataFrame) -> None:
    for fmt in ("parquet", "csv"):
        (OUT / fmt).mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "parquet" / f"{nombre}.parquet", index=False)
    df.to_csv(OUT / "csv" / f"{nombre}.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    X, y, a = cargar()
    print(f"{len(y)} provincias, {int(y.sum())} con CPD, {X.shape[1]} variables")
    prob, filas = {}, []
    base = np.full(len(y), y.mean())
    filas.append({"modelo": "Línea base (siempre la proporción)", "pr_auc": average_precision_score(y, base),
                  "roc_auc": 0.5, "aciertos_en_las_14_primeras": np.nan, "n_positivos": int(y.sum()), "n": len(y)})
    for nombre, m in modelos().items():
        prob[nombre] = leave_one_out(m, X, y)
        filas.append({**metricas(y, prob[nombre], nombre), **intervalo_bootstrap(y, prob[nombre])})
        print("  LOO hecho:", nombre)
    # la propia nota TOPSIS como «modelo»: solo existe para 45 provincias
    rk = pd.read_parquet(OUT / "parquet" / "ranking_provincias.parquet")[["provincia_key", "nota_topsis"]]
    t = a[["provincia_key"]].merge(rk, on="provincia_key", how="left")
    ok = t["nota_topsis"].notna().to_numpy()
    filas.append({**metricas(y[ok].reset_index(drop=True), t.loc[ok, "nota_topsis"].to_numpy(), "Nota TOPSIS (45 provincias, sin entrenar)")})
    res = pd.DataFrame(filas)
    # los modelos entrenados, también sobre las mismas 45 para comparar con TOPSIS en igualdad
    for nombre in modelos():
        r45 = metricas(y[ok].reset_index(drop=True), prob[nombre][ok], f"{nombre} (mismas 45)")
        res = pd.concat([res, pd.DataFrame([r45])], ignore_index=True)
    guardar("auditoria_cpd_metricas", res)
    print(res.round(3).to_string(index=False))
    elegido = elegir(res)
    print("Modelo de control elegido (el más simple dentro de la tolerancia):", elegido)

    print("Calculando importancias (validación cruzada repetida)...", flush=True)
    imp_rf = importancia_permutacion(X, y)
    imp_xgb = importancia_shap_xgb(X, y)
    bl_rf, bl_xgb = por_bloque(imp_rf), por_bloque(imp_xgb)
    pesos = pd.Series(cargar_config()["ranking"]["pesos"])
    cmp_ = pd.DataFrame({"peso_ranking_pct": pesos, "importancia_rf_pct": bl_rf, "importancia_xgb_shap_pct": bl_xgb}).fillna(0)
    cmp_.index.name = "bloque"
    cmp_ = cmp_.reset_index()
    guardar("auditoria_cpd_importancias_bloque", cmp_)
    var = pd.DataFrame({"variable": X.columns, "bloque": X.columns.map(BLOQUE), "importancia_rf": imp_rf.values,
                        "shap_xgb": imp_xgb.values}).sort_values("importancia_rf", ascending=False)
    guardar("auditoria_cpd_importancias_variable", var)
    print(cmp_.round(1).to_string(index=False))
    print(var.head(8).round(4).to_string(index=False))

    pr = a[["provincia", "n_cpds_existentes"]].copy()
    for nombre in modelos():
        pr[f"prob_{nombre}"] = prob[nombre]
    pr = pr.merge(a[["provincia", "provincia_key"]], on="provincia").merge(rk, on="provincia_key", how="left")
    guardar("auditoria_cpd_probabilidades", pr)
    comp = pr.dropna(subset=["nota_topsis"])
    acuerdo = {n: float(spearmanr(comp["nota_topsis"], comp[f"prob_{n}"])[0]) for n in modelos()}
    print("Spearman entre TOPSIS y probabilidad de cada modelo:", {k: round(v, 2) for k, v in acuerdo.items()})
    sin = pr[pr["n_cpds_existentes"] == 0].sort_values(f"prob_{elegido}", ascending=False).head(6)
    print("Provincias SIN CPD que más se parecen a las que sí lo tienen:", ", ".join(sin["provincia"]))
    guardar("auditoria_cpd_resumen", pd.DataFrame([{"modelo_elegido": elegido, **{f"spearman_topsis_{k}": v for k, v in acuerdo.items()},
                                                    "sin_cpd_mas_parecidas": ", ".join(sin["provincia"])}]))
    m = modelos()[elegido]; m.fit(X, y)
    MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelo": m, "variables": list(X.columns), "nombre": elegido}, MODELOS / "auditoria_cpd_modelo.joblib")


if __name__ == "__main__":
    main()
