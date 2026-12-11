"""
Genera docs/Proyecto3-CPD.docx (documentación técnica en inglés, una sección por fase).

Entrada : data/clean/informe_calidad.csv (métricas generadas por etl/limpieza_datasets.py)
Salida  : docs/Proyecto3-CPD.docx
Ejecutar: python docs/generar_documentacion.py
Cada nueva fase del proyecto añade una función `fase_N(doc)` y se llama desde main().
"""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc_fase3 import fase_3, notas_equipo, explorador, repositorio  # noqa: E402
from doc_fase4 import fase_4, cobertura_temporal, chat_estudios, segunda_descarga  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def tabla(doc, cabecera, filas, estilo="Light Grid Accent 1"):
    """Inserta una tabla con cabecera y filas (listas de str)."""
    t = doc.add_table(rows=1, cols=len(cabecera))
    t.style = estilo
    for i, h in enumerate(cabecera):
        t.rows[0].cells[i].text = h
    for f in filas:
        c = t.add_row().cells
        for i, v in enumerate(f):
            c[i].text = str(v)
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)
    doc.add_paragraph()


def bullets(doc, items):
    for i in items:
        doc.add_paragraph(i, style="List Bullet")


def portada(doc):
    doc.add_heading("Data Center (CPD) Siting Viability Platform", 0)
    p = doc.add_paragraph("Project 3 - Technical Documentation")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.add_paragraph("Master in AI and Big Data (Stucom). This living document records every phase of the "
                      "project: what was done, how it was done and why. It is updated after each change.")
    doc.add_heading("1. Project overview", 1)
    doc.add_paragraph(
        "The goal is a Big Data platform that, for any Spanish municipality, computes an overall viability "
        "score for installing a large data center and forecasts its operational sustainability (energy, "
        "water, costs, ROI). It includes a scenario simulator, interactive dashboards and time-series "
        "forecasts (for example, 10-year electricity demand).")
    tabla(doc, ["Phase", "Description", "Status"], [
        ["1", "Identification and collection of data sources", "Done"],
        ["2", "Ingestion into the Data Lake (raw) and cleaning/transformation (clean, CSV + Parquet)", "Done"],
        ["3", "Municipality master table (INE code) and Data Warehouse (star schema)", "Done"],
        ["4", "Exploratory data analysis and correlations", "Done"],
        ["5", "Machine Learning models and time-series forecasting", "Pending"],
        ["6", "Scenario simulator and interactive dashboards", "Pending"],
    ])


def fase_1(doc):
    doc.add_heading("2. Phase 1 - Data source identification", 1)
    doc.add_paragraph(
        "The team collected the raw datasets in a shared Google Drive folder (DatasetsBrutos), organised by "
        "theme. Each theme folder carries a notes document written by the team with reading hints "
        "(separators, decimal marks, filters). Those notes drive the cleaning rules in Phase 2.")
    tabla(doc, ["Theme", "Dataset", "Source", "Granularity / period"], [
        ["Energy", "Electricity demand, wind generation, solar generation, energy price", "Red Eléctrica (ESIOS)", "Hourly, 2020-2025, Peninsula / Spain"],
        ["Climate", "Daily weather by station", "AEMET", "Daily, 2020-2025, 881 stations"],
        ["Water", "Reservoir levels (weekly snapshot + coordinates); water indicators by region", "MITECO, INE", "Snapshot 2026; biennial 2018-2024 by region"],
        ["Demography", "Population, age structure, education level, population 15+ by age/education", "INE", "Municipality, 2022-2025"],
        ["Land", "Urban land price (EUR/m2)", "MIVAU (Table 4)", "Quarterly 2004-2026, province / region"],
        ["Telecom", "Fixed/mobile telecom by province; existing data centers; Internet Exchange Points", "CNMC, PeeringDB", "Yearly 2007-2025; current snapshot"],
    ])


def fase_2(doc, inf):
    doc.add_heading("3. Phase 2 - Ingestion, cleaning and transformation", 1)
    doc.add_heading("3.1 Ingestion into the Data Lake (raw layer)", 2)
    bullets(doc, [
        "The Drive folder was downloaded as a single ZIP (about 94 MB compressed, 41 data files plus 5 notes "
        "documents). The Drive connector cannot move files of 44-114 MB, so the download was done from the "
        "browser after signing in to Google; the ZIP was extracted into an isolated temporary folder.",
        "Files were copied unchanged into data/raw/<theme>/ (the raw layer is immutable). The team notes "
        "(.docx) were kept in docs/notas_fuentes/ as lineage evidence.",
        "Python environment: the project .venv; dependencies installed: pandas 3.1, pyarrow 26, xlrd, "
        "openpyxl, python-docx.",
    ])
    doc.add_paragraph("Data Lake layout (themed folders, identical in every layer):")
    doc.add_paragraph(
        "data/raw/<theme>/ -> data/clean/csv/<theme>/ (readable, used by Streamlit) and "
        "data/clean/parquet/<theme>/ (same content, compressed, for heavy loads).\n"
        "Themes: energia/{demanda_electrica, generacion_eolica, generacion_solar, precio_energia}, clima, "
        "agua, demografia, suelo, telecomunicaciones.")

    doc.add_heading("3.2 Cleaning rules common to all datasets", 2)
    bullets(doc, [
        "All files read as UTF-8 (BOM removed) and written as UTF-8; the byte-level check confirmed the "
        "accents are correct in the sources.",
        "Placeholders 'N/A', 'n.s.' and '.' become missing values (never zero).",
        "Outliers are flagged in a boolean column and never deleted: a demand peak is real information for "
        "a data center.",
        "Every table is written twice (CSV and Parquet) by a single function, so both formats are always "
        "identical. A quality report (data/clean/informe_calidad.csv) records rows in/out and nulls.",
        "The whole process is one script, etl/limpieza_datasets.py, runnable per theme.",
    ])

    doc.add_heading("3.3 Transformations by theme", 2)
    doc.add_heading("Energy (Red Eléctrica)", 3)
    bullets(doc, [
        "Six yearly files per series were merged. Timestamps carry +01:00/+02:00 offsets, so they were "
        "converted to UTC (removes the daylight-saving duplicates/gaps) and the Madrid local time was kept.",
        "A complete hourly grid was rebuilt; gaps of up to 3 hours are interpolated and flagged "
        "(dato_imputado). No gaps were found (52,608 rows = 2,192 days x 24 h).",
        "Calendar variables (year, month, day, hour, weekday, weekend, season), as requested by the team's "
        "tip sheet.",
        "Difference versus the same day of the previous year, using 364 days so weekday/weekend is "
        "respected (absolute and %), and deviation versus the monthly mean of the same year.",
        "Outliers flagged with the IQR rule inside each month and hour group.",
    ])
    doc.add_heading("Climate (AEMET)", 3)
    bullets(doc, [
        "Decimal comma converted to float; columns with more than 70% nulls (pressure, sunshine) and the "
        "time-of-day columns were dropped; column names standardised (temp_media, temp_max, hum_media...).",
        "Extreme-heat day flag (max temperature >= 35 C) and calendar variables.",
        "Derived table clima_provincia_mensual: monthly province aggregates (mean/max temperature, "
        "humidity, wind, extreme-heat station-days). Precipitation and heat days are sums over stations "
        "and are named accordingly; they are intensity indicators, not areal totals.",
    ])
    doc.add_heading("Water", 3)
    bullets(doc, [
        "INE: the region prefix that leaked into the Indicator column (e.g. 'Principado de, 1. Volume...') "
        "was split out; the 8 clean indicators remain for 19 territories.",
        "Reservoirs (semicolon-separated, decimal comma): a drought-anomaly column was added "
        "(current fill % minus 10-year average %). The coordinates file was cleaned for mapping.",
    ])
    doc.add_heading("Demography (INE)", 3)
    bullets(doc, [
        "The INE exports store all dimensions in one text field ('Municipality. Sex. Age. ...') and the "
        "field order changes between rows. Each dimension is identified by its content, with 'Total' as "
        "the default, producing tidy columns (municipality, sex, age group, nationality, education, year, "
        "value).",
        "Derived table indice_envejecimiento: % of population aged 65+ per municipality.",
        "Row counts match the raw files exactly (no row lost).",
    ])
    doc.add_heading("Land price (MIVAU)", 3)
    bullets(doc, [
        "The Excel has a 3-row header (year / '(trimestre)' / quarter) and mixed territory levels. It was "
        "reshaped to long format; provinces were told apart from regions with a closed list of the 18 regions; "
        "single-province regions are flagged.",
        "'n.s.' and '.' became missing values. A 2021-2025 annual mean per territory was generated to "
        "align with the other blocks.",
    ])
    doc.add_heading("Telecommunications", 3)
    bullets(doc, [
        "CNMC: semicolon/decimal comma, 'N/A' to null. Two derived tables for 2021+: FTTH lines and "
        "penetration per province/year (all operators summed) and mobile base stations per type.",
        "Existing data centers: province derived from the first two digits of the postal code (the state "
        "column had 28 nulls); only 2 centers remain without province. Technical e-mail addresses were "
        "dropped from the IXP table (contact data without analytic use).",
    ])

    doc.add_heading("3.4 Results", 2)
    filas = [[r.tema, r.dataset, f"{int(r.filas_raw):,}" if pd.notna(r.filas_raw) else "-",
              f"{int(r.filas_clean):,}", int(r.columnas), f"{r.pct_nulos}%"] for r in inf.itertuples()]
    tabla(doc, ["Theme", "Clean dataset", "Raw rows (source)", "Clean rows", "Columns", "Nulls"], filas)
    doc.add_paragraph("Size: raw 432 MB; clean CSV 402 MB; clean Parquet 33 MB (about 12x smaller).")

    doc.add_heading("3.5 Data-quality findings and open issues", 2)
    bullets(doc, [
        "The INE files contain municipality names but no INE 5-digit code, and homonymous municipalities "
        "(e.g. Arroyomolinos) appear several times. They were kept and numbered (n_homonimo). Joining "
        "every source by INE code was solved in Phase 3 with a municipality master table (section 4).",
        "The file named 'Tasa_Desempleo_ine' does not contain unemployment: it holds the population aged "
        "15+ by age group and studies status. It was cleaned as such and renamed "
        "poblacion_15mas_edad_estudios. A real unemployment source has to be added.",
        "The aging file only covers Valencia province (267 municipalities); the other INE tables cover "
        "about 8,100 municipalities.",
        "Energy series are Peninsula-wide (price: Spain); provincial splitting needs allocation "
        "coefficients (the previous ETL used them).",
        "Land price is per province/region, not per municipality; suitable for a province-level feature.",
        "Telecom and land tables use province names; they must be mapped to INE province codes.",
    ])


def main():
    inf = pd.read_csv(ROOT / "data" / "clean" / "informe_calidad.csv")
    doc = Document()
    portada(doc)
    fase_1(doc)
    fase_2(doc, inf)
    fase_3(doc, tabla, bullets)
    notas_equipo(doc, tabla, bullets)
    explorador(doc, tabla, bullets)
    repositorio(doc, tabla, bullets)
    fase_4(doc, tabla, bullets)
    cobertura_temporal(doc, tabla, bullets)
    chat_estudios(doc, tabla, bullets)
    segunda_descarga(doc, tabla, bullets)
    out = ROOT / "docs" / "Proyecto3-CPD.docx"
    doc.save(out)
    print("Documento generado:", out)


if __name__ == "__main__":
    main()
