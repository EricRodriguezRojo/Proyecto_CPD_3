# Data Center (CPD) Siting Viability Platform

Project 3 of the Master in AI & Big Data (Stucom). A Big Data platform that, for any Spanish municipality,
will compute a viability score for installing a large data center and forecast energy, water, cost and ROI,
with a scenario simulator and dashboards.

## Status

| Phase | Description | Status |
|---|---|---|
| 1 | Data source identification | Done |
| 2 | Ingestion, cleaning and transformation (CSV + Parquet) | Done |
| 3 | Municipality master table (INE code) and Data Warehouse (star schema) | Done |
| 3b | Streamlit data explorer | Done |
| 4 | Exploratory analysis and correlations | Done |
| 5 | Machine Learning models and time series | Done |
| 6 | Scenario simulator, dashboards and assistant | Done |

## Project layout

```
data/raw/<theme>/          raw layer (downloaded from the shared Drive; not versioned except small reference files)
data/clean/{csv,parquet}/  clean layer, same themed folders (energia, clima, agua, demografia, suelo, telecomunicaciones, territorio)
data/warehouse/            star-schema warehouse: cpd_dwh.duckdb + CSV/Parquet copies
etl/                       limpieza_datasets.py -> territorio.py -> construir_dwh.py -> analisis_eda.py
data/analysis/             EDA outputs (correlations, energy vs climate, key findings)
modelos/                   Phase 5: formulas, trends, demand forecast, ranking, control models, simulator engine, assistant
app/streamlit_app.py       data explorer + simulator, model dashboard and assistant (app/simulador_cpd.py, app/chat_cpd.py);
                           whole web in English or Spanish (language switch; app/idioma_app.py)
tests/                     automated tests (pytest): simulator and assistant, independent re-calculation of every figure the chat shows
                           (verificacion_independiente.py, casos_chat.py) and a smoke test of the web (test_web_humo.py)
```

## How to run

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt        # everything (ETL, models, app, tests). Python 3.11+
# only to RUN the web app on a server: .venv\Scripts\python.exe -m pip install -r requirements-app.txt

# 1. Put the raw datasets under data/raw/<theme>/, then:
.venv\Scripts\python.exe etl/limpieza_datasets.py      # clean -> data/clean (CSV + Parquet)
.venv\Scripts\python.exe etl/territorio.py             # municipality master table
.venv\Scripts\python.exe etl/construir_dwh.py          # data warehouse
.venv\Scripts\python.exe etl/analisis_eda.py           # EDA and correlations -> data/analysis

# 2. Models (Phase 5), in this order; each writes to data/analysis (and data/models)
.venv\Scripts\python.exe modelos/tendencias.py            # Theil-Sen + Mann-Kendall trends
.venv\Scripts\python.exe modelos/prevision_demanda.py     # Prophet demand forecast 2026-2035 (slow)
.venv\Scripts\python.exe modelos/ranking_multicriterio.py # TOPSIS ranking, sensitivity and validation
.venv\Scripts\python.exe modelos/auditoria_cpd.py         # control with logistic / Random Forest / XGBoost (slow)
.venv\Scripts\python.exe modelos/simulador.py 30 aire     # simulator engine from the console

# 3. Tests
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe -X utf8 tests/casos_chat.py      # 34 cases with verdict

# Chat assistant on its own: shows only the chat, in English or Spanish (language switch on top; recommends provinces; rule based, no API key)
.venv\Scripts\streamlit.exe run app/chat_cpd.py           # or lanzar_asistente.bat

# Chat prototype (higher-education yes/no, reuses chatbot_template rules)
.venv\Scripts\streamlit.exe run app/chat_estudios.py   # or lanzar_chat.bat

# Full app: opens on the chat (sidebar folded); simulator, model dashboard and the data explorer are in the sidebar
.venv\Scripts\streamlit.exe run app/streamlit_app.py   # or double-click lanzar_app.bat
```

The three largest clean CSVs and the DuckDB file are not versioned (size); the ETL scripts recreate them.

## Known limitations

INE files have no municipality code (linked by name), the file named
`Tasa_Desempleo_ine` is not unemployment, several indicators exist only at province level, and municipality
coordinates are still missing.

## Language

The whole web (assistant, simulator, model dashboard and data explorer) is available in English and Spanish. English is the default; use the
*English / Español* switch (chat header and sidebar), `?lang=es` in the address, or the `CPD_IDIOMA=es` environment variable.
