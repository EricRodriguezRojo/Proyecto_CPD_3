# Data Center (CPD) Siting Viability Platform

Project 3 of the Master in AI & Big Data (Stucom). A Big Data platform that, for any Spanish municipality,
will compute a viability score for installing a large data center and forecast energy, water, cost and ROI,
with a scenario simulator and dashboards.

> Full technical documentation (in English, one section per phase): `docs/Proyecto3-CPD.docx`.

## Status

| Phase | Description | Status |
|---|---|---|
| 1 | Data source identification | Done |
| 2 | Ingestion, cleaning and transformation (CSV + Parquet) | Done |
| 3 | Municipality master table (INE code) and Data Warehouse (star schema) | Done |
| 3b | Streamlit data explorer | Done |
| 4 | Exploratory analysis and correlations | Done |
| 5 | Machine Learning models and time series | Pending |
| 6 | Scenario simulator and dashboards | Pending |

## Project layout

```
data/raw/<theme>/          raw layer (downloaded from the shared Drive; not versioned except small reference files)
data/clean/{csv,parquet}/  clean layer, same themed folders (energia, clima, agua, demografia, suelo, telecomunicaciones, territorio)
data/warehouse/            star-schema warehouse: cpd_dwh.duckdb + CSV/Parquet copies
etl/                       limpieza_datasets.py -> territorio.py -> construir_dwh.py -> analisis_eda.py
data/analysis/             EDA outputs (correlations, energy vs climate, key findings)
app/streamlit_app.py       data explorer
docs/                      Word documentation generator, diagrams, example SQL, team notes
```

## How to run

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install pandas pyarrow xlrd openpyxl duckdb streamlit plotly matplotlib python-docx scipy

# 1. Put the raw datasets under data/raw/<theme>/ (see docs), then:
.venv\Scripts\python.exe etl/limpieza_datasets.py      # clean -> data/clean (CSV + Parquet)
.venv\Scripts\python.exe etl/territorio.py             # municipality master table
.venv\Scripts\python.exe etl/construir_dwh.py          # data warehouse
.venv\Scripts\python.exe etl/analisis_eda.py           # EDA and correlations -> data/analysis
.venv\Scripts\python.exe docs/generar_documentacion.py # Word documentation

# Chat prototype (higher-education yes/no, reuses chatbot_template rules)
.venv\Scripts\streamlit.exe run app/chat_estudios.py   # or lanzar_chat.bat

# Data explorer
.venv\Scripts\streamlit.exe run app/streamlit_app.py   # or double-click lanzar_app.bat
```

The three largest clean CSVs and the DuckDB file are not versioned (size); the ETL scripts recreate them.

## Known limitations

See section 4.4 of the documentation: INE files have no municipality code (linked by name), the file named
`Tasa_Desempleo_ine` is not unemployment, several indicators exist only at province level, and municipality
coordinates are still missing.
