"""Sección de la Fase 3 (tabla maestra de municipios + Data Warehouse) del documento Word.

La llama docs/generar_documentacion.py. Los números (filas, columnas, resultados de consultas) se leen en
directo de data/warehouse/cpd_dwh.duckdb para que el documento nunca se desincronice de los datos.
"""
from pathlib import Path

import duckdb
import pandas as pd
from docx.shared import Inches

ROOT = Path(__file__).resolve().parents[1]


def fase_3(doc, tabla, bullets):
    con = duckdb.connect(str(ROOT / "data" / "warehouse" / "cpd_dwh.duckdb"), read_only=True)
    doc.add_heading("4. Phase 3 - Municipality master table and Data Warehouse", 1)
    doc.add_paragraph(
        "Phase 2 left us with clean files, one per topic. Phase 3 makes them work together. It has two "
        "parts: (A) a master table that gives every municipality a unique identifier, and (B) a Data "
        "Warehouse that organises all the data so it can be queried with SQL.")

    # ---------------------------------------------------------------- Part A
    doc.add_heading("4.1 Part A - The municipality master table", 2)
    doc.add_heading("What problem does it solve?", 3)
    doc.add_paragraph(
        "Every source names places in its own way. The INE demographic files use the municipality name "
        "(without a code), the climate files use the province in capitals, the land-price file writes "
        "'Coruna (A)' and the telecom file writes 'Coruna, A'. If two tables name a place differently, a "
        "computer cannot match them. Worse, several municipalities share a name (for example, there are "
        "several 'Arroyomolinos' in different provinces).")
    doc.add_paragraph(
        "The solution is the same one a country uses for people: a national ID number. Spain's statistics "
        "office (INE) gives every municipality a 5-digit code (2 digits for the province + 3 for the "
        "municipality). The master table is simply the official list of all municipalities with that code, "
        "so every other table can be linked to it.")
    doc.add_heading("How it was built", 3)
    bullets(doc, [
        "Source: the official INE dictionary of municipality codes (1 January 2026), downloaded from "
        "ine.es and stored unchanged in data/raw/territorio/. It contains 8,132 municipalities.",
        "Added the province name (52 provinces), the autonomous community (19 regions) and a flag for "
        "municipalities whose name is shared with another one (34 municipalities, 17 names).",
        "Linked the INE demographic files (which only have names) to the code. The matching tries, in "
        "order: exact name; name without accents or capitals; each half of bilingual names "
        "('Atez/Atetz'); a short list of municipalities that were renamed; and a very similar name "
        "(spelling variants). Every link records how it was found (column 'metodo').",
        "Province names from the other sources (climate, land price, telecom, reservoirs) were mapped to "
        "the same province code using a list of known spelling variants.",
        "Script: etl/territorio.py. Output: data/clean/{csv,parquet}/territorio/.",
    ])
    enl = pd.read_parquet(ROOT / "data" / "clean" / "parquet" / "territorio" / "demografia_enlace_municipio.parquet")
    r = enl["metodo"].value_counts()
    doc.add_paragraph(f"Result of linking the {len(enl):,} names found in the demographic files:")
    otros = int(r.get("alias_manual", 0) + r.get("parte_bilingue", 0) + r.get("aproximado", 0))
    tabla(doc, ["Method", "Names", "Meaning"], [
        ["exacto", int(r.get("exacto", 0)), "Name identical to the INE list"],
        ["alias_manual / parte_bilingue / aproximado", otros, "Renamed municipalities, bilingual names, spelling variants"],
        ["ambiguo", int(r.get("ambiguo", 0)), "Same name in several provinces: cannot be assigned safely, excluded from the warehouse"],
        ["sin_coincidencia", int(r.get("sin_coincidencia", 0)), "No match found (Candin, Masarac): left out"],
    ])
    doc.add_paragraph(
        "In total 99.7% of the names are linked. The excluded ones are fewer than 0.5% of municipalities; "
        "they could be recovered later with an extra source that carries the province.")

    # ---------------------------------------------------------------- Part B
    doc.add_heading("4.2 Part B - The Data Warehouse (star schema)", 2)
    doc.add_heading("What is a Data Warehouse?", 3)
    doc.add_paragraph(
        "The Data Lake holds files as they come, grouped by topic. A Data Warehouse is the next step: the "
        "same data reorganised in a clean, related set of tables so that questions such as 'which province "
        "is cold, has cheap land and good fibre?' can be answered with a few lines of SQL instead of opening "
        "six different files.")
    doc.add_heading("What is a star schema? (a receipt analogy)", 3)
    doc.add_paragraph(
        "Think of a shop receipt. A line on the receipt says 'customer 17 bought product 52 on day 3 and "
        "paid 12 EUR'. It does not repeat the customer's name or the product description; it only holds "
        "numbers (17, 52) that point to separate lists where the details live.")
    bullets(doc, [
        "Fact table (the receipt line): the measurements, in numbers. Example: 'province 50, year 2025: "
        "land price 127 EUR/m2'.",
        "Dimension tables (the lists): the context that explains the keys. Example: 'province 50 is "
        "Zaragoza, in Aragon'; 'time key 20250101 is 1 January 2025, winter'.",
        "Drawn with the fact table in the middle and the dimensions around it, the diagram looks like a "
        "star - hence the name.",
        "Linking a fact row to its description is just a SQL JOIN on the key.",
    ])
    doc.add_paragraph(
        "Why it helps: each piece of information is stored once (a correction is made in one place), "
        "queries are simple and fast, and machine-learning models, dashboards and the simulator all read "
        "from the same trusted tables.")
    doc.add_picture(str(ROOT / "docs" / "img" / "star_schema.png"), width=Inches(6.3))

    doc.add_heading("Tables of the warehouse", 3)
    desc = {
        "dim_tiempo": ("Dimension", "One row per day 2020-2026: year, quarter, month, weekday, season"),
        "dim_provincia": ("Dimension", "52 provinces with their region"),
        "dim_municipio": ("Dimension", "Municipalities with their official INE code"),
        "dim_cpd_existente": ("Dimension", "Existing data centers in Spain (PeeringDB) with province"),
        "dim_ixp": ("Dimension", "Internet Exchange Points (low-latency backbone nodes)"),
        "fact_energia_horaria": ("Fact", "Hourly demand, wind, solar and price (Spain, 2020-2025)"),
        "fact_clima_provincia_mes": ("Fact", "Monthly climate per province: temperature, humidity, wind, extreme-heat days"),
        "fact_suelo_provincia_anio": ("Fact", "Yearly land price per province (EUR/m2)"),
        "fact_telecom_provincia_anio": ("Fact", "Yearly FTTH lines, penetration and mobile base stations per province"),
        "fact_agua_provincia": ("Fact", "Reservoir fill, capacity and drought anomaly per province (latest snapshot)"),
        "fact_demografia_municipio_anio": ("Fact", "Population (total, men, women) and % with higher education per municipality"),
        "analytic_municipio_features": ("Analytic table", "One row per municipality with every indicator joined (input for EDA, ML and the simulator)"),
    }
    filas = []
    for t, (tipo, d) in desc.items():
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchall()[0][0]
        c = con.execute("SELECT COUNT(*) FROM information_schema.columns WHERE table_name = ?", [t]).fetchall()[0][0]
        filas.append([t, tipo, f"{n:,}", c, d])
    tabla(doc, ["Table", "Type", "Rows", "Columns", "Content"], filas)
    doc.add_paragraph(
        "Key convention: tiempo_key = YYYYMMDD of the date; yearly facts use 1 January (20250101) and monthly "
        "facts the first day of the month. Provincial indicators (climate, land, telecom, reservoirs) are "
        "attached to each municipality through its province in the analytic table, because the sources are "
        "only available at province level.")

    doc.add_heading("How it was built", 3)
    bullets(doc, [
        "Script etl/construir_dwh.py reads the clean Parquet files and the master table, builds each table "
        "with pandas and loads it into DuckDB (an embedded SQL database: no server to install).",
        "Primary and foreign keys are declared in the dimension tables, so the database itself rejects "
        "inconsistent links.",
        "Energy series are merged on the UTC timestamp; provinces with two spellings in the climate source "
        "(for example 'BALEARES' and 'ILLES BALEARS') are merged weighting by number of stations.",
        "Every table is also exported to data/warehouse/csv/ (for Streamlit) and data/warehouse/parquet/.",
        "Output: data/warehouse/cpd_dwh.duckdb (about 17 MB including the CSV and Parquet copies).",
        "Run order: limpieza_datasets.py -> territorio.py -> construir_dwh.py -> generar_documentacion.py.",
    ])

    doc.add_heading("4.3 Example queries (real results)", 2)
    doc.add_paragraph("The same queries are stored in docs/consultas_ejemplo.sql.")
    doc.add_paragraph("Q1 - Peak and average hourly electricity demand per year (fact table + time dimension):")
    r = con.execute("SELECT t.anio, MAX(f.demanda_electrica_mw), ROUND(AVG(f.demanda_electrica_mw)) "
                    "FROM fact_energia_horaria f JOIN dim_tiempo t USING (tiempo_key) GROUP BY t.anio ORDER BY t.anio").fetchall()
    tabla(doc, ["Year", "Peak demand (MW)", "Mean demand (MW)"], [[a, f"{b:,.0f}", f"{c:,.0f}"] for a, b, c in r])
    doc.add_paragraph("Q2 - Coldest provinces (cheaper cooling) with land price and fibre lines:")
    r = con.execute("""SELECT p.provincia, ROUND(AVG(c.temp_media),1), s.precio_eur_m2, tel.lineas_ftth
        FROM fact_clima_provincia_mes c JOIN dim_provincia p USING (provincia_key)
        JOIN fact_suelo_provincia_anio s ON s.provincia_key=c.provincia_key AND s.tiempo_key=20250101
        JOIN fact_telecom_provincia_anio tel ON tel.provincia_key=c.provincia_key AND tel.tiempo_key=20250101
        WHERE c.tiempo_key>=20240101 GROUP BY p.provincia, s.precio_eur_m2, tel.lineas_ftth ORDER BY 2 LIMIT 8""").fetchall()
    tabla(doc, ["Province", "Mean temp 2024-25 (C)", "Land 2025 (EUR/m2)", "FTTH lines 2025"],
          [[a, b, c, f"{d:,.0f}"] for a, b, c, d in r])
    doc.add_paragraph("These are descriptive queries, not recommendations: the viability score is computed in later phases.")

    doc.add_heading("4.4 Limitations found", 2)
    bullets(doc, [
        "Educational attainment exists for only 4,141 municipalities (mostly the larger ones), so "
        "pct_estudios_superiores is empty for about half of the municipalities. Population exists for "
        "99.6% of them.",
        "Climate, land price, telecom and reservoir data are per province, so all municipalities of a "
        "province share those values. Municipality-level climate would need coordinates and the nearest "
        "weather station (future improvement).",
        "Municipality coordinates are not in the INE dictionary; distances to IXP nodes and existing data "
        "centers will need an additional source (e.g. IGN) in a later phase.",
        "Reservoir data is a single snapshot (November 2026), not a time series; only 46 provinces have reservoirs.",
        "Energy data covers the whole Peninsula (price: Spain) and is not split by province.",
    ])
    doc.add_heading("4.5 Design decisions: what we chose, why, and what we gain", 2)
    doc.add_paragraph(
        "Every technical choice in Phases 2 and 3 was made to meet a requirement of the project "
        "(integrate heterogeneous data, keep it traceable, support dashboards, ML and a simulator) while "
        "keeping the system easy to install and run on a student laptop.")
    tabla(doc, ["Decision", "Alternatives considered", "Why we chose it", "What we gain"], [
        ["Data Lake in layers (raw -> clean -> warehouse)",
         "Overwrite the original files with cleaned ones",
         "The raw layer is never modified, so any cleaning step can be repeated or audited.",
         "Traceability and reproducibility: the whole pipeline can be re-run from the raw files."],
        ["Parquet next to CSV",
         "CSV only, or Excel",
         "Parquet is a compressed, typed, column-oriented format. CSV is kept because it is human-readable "
         "and simple to load in Streamlit (as requested by the team).",
         "Clean data went from 402 MB (CSV) to 33 MB (Parquet), about 12x smaller, with types preserved "
         "and much faster reads. Both formats are written by the same function, so they never differ."],
        ["Outliers flagged, not deleted",
         "Remove outliers with a statistical rule",
         "A demand peak or a heat wave is exactly what a data center must be designed for.",
         "No loss of real information; models can still choose to ignore flagged rows."],
        ["Dates converted to UTC (energy)",
         "Keep local time",
         "Local time repeats or skips an hour at daylight-saving changes.",
         "One unambiguous hourly timeline; no duplicated or missing hours."],
        ["Municipality master table with INE code",
         "Join the sources by name",
         "Names are ambiguous (several 'Arroyomolinos') and spelled differently by each source.",
         "A reliable key for every join, and a basis to extend the project to any Spanish municipality."],
        ["Star schema (facts + dimensions)",
         "One huge flat table; or the raw files joined ad hoc in every notebook",
         "Each indicator has a different granularity (hourly national, monthly provincial, yearly municipal). "
         "Forcing them into one table would repeat values millions of times.",
         "No duplicated data, one place to fix errors, simple and fast queries, and a shared base for "
         "EDA, ML models, the simulator and the dashboards."],
        ["Analytic table (1 row per municipality)",
         "Let every model join the tables itself",
         "ML models and the ranking need one row per candidate location.",
         "Ready-to-use feature table; guarantees every analysis uses the same definitions."],
        ["DuckDB as warehouse engine",
         "PostgreSQL / MySQL server; pandas only",
         "DuckDB is an embedded SQL engine: a Python library plus one file, no server, no administration. "
         "It reads Parquet directly and handles millions of rows on a laptop.",
         "Real SQL with primary/foreign keys (valuable for the specification and the demo video) and an "
         "installation manual that is just 'pip install'. The same tables remain available as CSV/Parquet "
         "for pandas and Streamlit, so nothing depends on DuckDB."],
        ["Province-level indicators attached to municipalities",
         "Invent municipality-level values",
         "Climate, land, telecom and reservoir sources only exist per province.",
         "Honest data: no fabricated precision. The limitation is documented (section 4.4) and can be "
         "improved with extra sources."],
    ])
    doc.add_paragraph(
        "Overall benefit: the platform answers questions at municipality level from heterogeneous, "
        "multi-granularity sources, is fully reproducible from a single command sequence, stays light "
        "enough to run anywhere, and leaves a clear, documented path to the next phases.")
    con.close()


def notas_equipo(doc, tabla, bullets):
    """Sección 5: cómo se aplicó cada nota/consejo de los documentos del equipo (trazabilidad)."""
    doc.add_heading("5. Team notes and how each one was applied", 1)
    doc.add_paragraph(
        "The team left reading hints and advice in short documents next to the datasets (copies in "
        "docs/notas_fuentes/). This table records how each one was handled, so the cleaning is traceable "
        "to the people who knew the data best.")
    tabla(doc, ["Note (source document)", "How it was applied", "Status"], [
        ["Reservoirs: semicolon separator, decimal comma; 10-year average gives drought anomaly (Water notes)",
         "Read with sep=';' and decimal=','; column anomalia_pct = fill % minus 10-year average %", "Applied"],
        ["INE water: remove community prefixes from the Indicator column (Water notes)",
         "Prefix split into its own column; 8 clean indicators for 19 territories", "Applied"],
        ["Current reservoir state with coordinates is optional, for maps (Water notes)",
         "Cleaned and used for the reservoir map in the Streamlit explorer", "Applied"],
        ["CNMC: sep=';', decimal=',', N/A is normal (Telecom notes)", "Read accordingly; N/A -> missing value", "Applied"],
        ["CNMC: keep year >= 2021 and FTTH lines summed over operators (Telecom notes)",
         "Table fibra_ftth_provincial (lines, penetration, operators)", "Applied"],
        ["CNMC: 'Accesos instalados' (Telecom notes)",
         "Table accesos_instalados_provincial (FTTH/FTTN and HFC DOCSIS 3.0)", "Applied (added after review)"],
        ["CNMC: base stations, keep 5G and LTE (Telecom notes)",
         "5G variants (NSA, SA, DSS) grouped as '5G'; GSM and UMTS discarded", "Applied (corrected after review)"],
        ["Data centers: province from the first 2 digits of the zip code, clean prefixes like 'E-08034' (Telecom notes)",
         "Non-digits stripped, province mapped from the code; 2 centers without valid zip remain unassigned", "Applied"],
        ["IXP nodes: proximity to backbone nodes (Telecom notes)",
         "Table kept; distances need municipality coordinates (pending)", "Partly (pending data)"],
        ["Land price: 3-row header, strip names, normalise names, to_numeric(coerce), single-province regions, "
         "2021-2025 quarterly mean (Land notes)",
         "All applied; full 2004-2026 series also kept", "Applied"],
        ["Advice: split date into day, hour, month, season", "Calendar columns on energy and climate", "Applied"],
        ["Advice: difference versus the same day", "Energy: % change versus the same weekday one year earlier (364 days)",
         "Applied to energy only"],
        ["Advice: deviations versus monthly means", "Energy: columns media_mensual and desv_vs_media_mensual",
         "Applied to energy only"],
        ["Advice: save cleaned data as Parquet", "Every clean table is written as Parquet and CSV", "Applied"],
        ["Provincial consumption coefficients (Madrid = 15.78%, 46 provinces, sum = 1.0) (Population-by-community doc)",
         "Stored in data/raw/energia/coeficientes/; daily provincial demand = peninsular demand x coefficient "
         "(table demanda_provincial_diaria, 100,832 rows) and fact_demanda_provincia_dia in the warehouse",
         "Applied (added after review)"],
    ])
    doc.add_paragraph(
        "Review result: two notes had been missed or only partly applied in the first pass (provincial "
        "coefficients; base-station filter and installed accesses). Both were fixed and the pipeline re-run. "
        "The difference-versus-same-day and monthly-deviation advice was applied to energy, where it was "
        "meant; it can be extended to climate if the team wants it.")


def explorador(doc, tabla, bullets):
    """Sección 6: explicación del explorador Streamlit."""
    doc.add_heading("6. Streamlit data explorer", 1)
    doc.add_paragraph(
        "To let the whole team read and discuss the data without writing code, the project includes a "
        "Streamlit web app. Every screen has a blue box that explains in plain language what is being "
        "shown, and every table can be downloaded as CSV.")
    tabla(doc, ["Section", "What you can do"], [
        ["Home", "Project phases, number of tables and rows, and why each data block matters for a data center"],
        ["Energy", "Daily evolution, hour-by-month heat map, change versus last year, estimated demand per province"],
        ["Climate", "Ranking of provinces by temperature, monthly evolution, extreme-heat index"],
        ["Water", "Reservoir map by fill level, drought anomaly per province, INE water indicators"],
        ["Demography", "Largest municipalities, municipality search, higher-education share, ageing"],
        ["Land price", "Ranking per province and quarterly history since 2004"],
        ["Telecom", "Fibre and 5G by province, map of existing data centers, IXP nodes"],
        ["Municipalities", "Filterable table of all 8,132 municipalities, scatter plots, correlation matrix, municipality profile"],
        ["Analysis (Phase 4)", "Hallazgos, distributions, Spearman correlations, energy vs climate, existing data centers, provisional ranking with adjustable weights"],
        ["Data Warehouse", "Star-schema diagram, preview of every table and a read-only SQL box"],
        ["Data quality", "Rows in/out and nulls per dataset, plus the known limitations"],
    ])
    bullets(doc, [
        "Code: app/streamlit_app.py. Launch: double-click lanzar_app.bat or run "
        "'streamlit run app/streamlit_app.py' from the project root.",
        "The app reads the Parquet files (fast) from data/clean and data/warehouse; no database server is needed.",
        "Every section was executed automatically with Streamlit's test runner (no errors) and the home "
        "page was checked visually in a browser.",
        "Provincial values shown at municipality level are labelled as provincial in the app.",
    ])


def repositorio(doc, tabla, bullets):
    """Sección 7: control de versiones en GitHub y gestión con issues."""
    doc.add_heading("7. Version control and project tracking (GitHub)", 1)
    doc.add_heading("What was done", 2)
    bullets(doc, [
        "A git repository was created and published to https://github.com/EricRodriguezRojo/Proyecto_CPD_3 "
        "(branch main).",
        "History is organised by project phase, one commit per deliverable, with conventional prefixes "
        "(feat, docs, chore): scaffolding, initial ETL, phase 2 data lake, phase 3 warehouse, Streamlit "
        "explorer and documentation.",
        "One GitHub issue per piece of completed work (and one per pending phase) records what was done, "
        "how, and why it matters; completed issues are closed with a link to the commit.",
        "A README explains the layout, the run order and the known limitations.",
        "Issues created: #1-#8 (completed work, closed with the commit that delivered it), #9-#11 (phases 4, "
        "5 and 6) and #12-#14 (technical debt: municipality coordinates, a real unemployment dataset, "
        "homonymous municipalities and education coverage).",
        "Authentication: the push used the stored Git credentials; the GitHub CLI was authorised with the "
        "browser device flow by the repository owner, so no password or token was ever shared.",
    ])
    doc.add_heading("How it is organised", 2)
    tabla(doc, ["Versioned", "Not versioned (and why)"], [
        ["Code (etl/, app/, docs/ generators), documentation, README", "Virtual environment (rebuildable)"],
        ["Clean data in Parquet and the small CSVs", "Raw layer data/raw: large, comes from the shared Drive "
         "(only the provincial coefficients and the INE municipality dictionary are kept)"],
        ["Warehouse tables as CSV and Parquet", "Three CSVs above 40 MB and the DuckDB file: they are "
         "recreated by the ETL scripts and would bloat the repository (GitHub limit: 100 MB per file)"],
        ["Team notes (docs/notas_fuentes)", "chatbot_template: an unrelated project with its own repository"],
    ])
    doc.add_heading("Why it matters", 2)
    bullets(doc, [
        "Traceability: every change has an author, a date and a reason, which the grading rubric values "
        "(well-organised repository, good practices).",
        "Teamwork: both team members work on the same code and can review each other's changes.",
        "Reproducibility: anyone can clone the repository, download the raw data and rebuild every table "
        "with four commands.",
        "Issues turn the work into a visible backlog: what is done, what is pending and what was learnt.",
    ])
