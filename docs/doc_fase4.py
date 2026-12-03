"""Sección 8 del Word: Fase 4 (EDA y correlaciones). Lee los hallazgos reales de data/analysis/hallazgos_clave.csv."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def fase_4(doc, tabla, bullets):
    """Documenta qué se hizo, cómo y por qué en la Fase 4."""
    doc.add_heading("8. Phase 4 - Exploratory data analysis and correlations", 1)
    doc.add_heading("What was done", 2)
    bullets(doc, [
        "Exploratory Data Analysis (EDA) means looking at the data carefully before modelling: how each variable "
        "is distributed, which variables move together and what surprises exist. Script: etl/analisis_eda.py; "
        "outputs in data/analysis/ (CSV and Parquet).",
        "A province-level analytic table (analytic_provincia_features, 52 rows) was added to the warehouse.",
        "Outputs: descriptive statistics, a Spearman correlation matrix and ranked pairs, daily energy-versus-climate "
        "table, demand by temperature band, existing data centers versus territorial variables, and a provisional "
        "province ranking.",
        "The Streamlit explorer has a new 'Analysis' section with six tabs explaining each result in plain language.",
    ])
    doc.add_heading("How and why", 2)
    bullets(doc, [
        "Correlations are computed per province (n = 52), not per municipality: climate, land price, telecom and "
        "reservoir data only exist at province level, so repeating them across ~8,000 municipalities would give "
        "artificially strong and meaningless statistics.",
        "Spearman (rank) correlation was chosen instead of Pearson because variables such as population are very "
        "skewed and the relationships are not necessarily linear.",
        "Correlation is not causation, and with many pairs some will look significant by chance; the app says so.",
        "The provisional ranking uses equal-weight climate, land, connectivity and water factors with adjustable "
        "weights. It is explicitly NOT the final viability score: energy availability, regulatory risk and "
        "learned weights are added in Phase 5.",
    ])
    doc.add_heading("Key findings", 2)
    ruta = ROOT / "data" / "analysis" / "hallazgos_clave.csv"
    if ruta.exists():
        h = pd.read_csv(ruta)
        tabla(doc, ["Topic", "Finding"], h[["tema", "hallazgo"]].astype(str).values.tolist())
    doc.add_heading("Important caveats", 2)
    bullets(doc, [
        "Provincial electricity demand is an allocation of national demand using the team's coefficients. These "
        "coefficients turned out to be almost identical to each province's population share (r = 0.9999), so "
        "provincial demand carries no information beyond population. Earlier sections call them 'consumption "
        "coefficients'; they should be read as population-based. A real provincial consumption source would improve this.",
        "Only 14 provinces have an existing data center, so comparisons with them are indications, not proof.",
    ])
    doc.add_heading("Design note for Phases 5 and 6: conversational recommender", 2)
    doc.add_paragraph(
        "The team's idea is that the final AI works like a chatbot: it asks the user for the minimum inputs it needs "
        "(for example IT power in MW, cooling type, PUE, budget, required renewable share) and only then returns a "
        "location recommendation with risks and ROI. Phase 6 will therefore define which inputs are mandatory, which "
        "are optional with sensible defaults, and the question flow that fills the gaps.")
