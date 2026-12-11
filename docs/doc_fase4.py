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


def cobertura_temporal(doc, tabla, bullets):
    """Sección 9: años cubiertos por cada fuente y qué implica para el análisis y los modelos."""
    doc.add_heading("9. Temporal coverage and data gaps", 1)
    doc.add_paragraph(
        "Not every source reaches far back in time. Some datasets available to the team only contain the "
        "latest one or two years, and for several indicators no historical series could be found. This matters "
        "because trends, time-series models and 10-year forecasts need history. The table lists what each block "
        "actually covers after cleaning.")
    tabla(doc, ["Block", "Period covered", "Granularity", "Consequence"], [
        ["Electricity (demand, wind, solar, price)", "2020-2025 (52,608 hourly records)", "National, hourly",
         "Six years: enough for seasonality and a 10-year forecast, but few years to learn long-term trends."],
        ["Climate (AEMET)", "2020-2025", "Province, monthly (daily by station)", "Short for climate-change trends."],
        ["Population by municipality", "2024-2025 only", "Municipality, yearly",
         "Only two points: population growth by municipality cannot be measured reliably."],
        ["Educational attainment / population 15+", "2024 only", "Municipality (~4,100)", "A snapshot; no evolution."],
        ["Population by age", "2022 only", "Municipality", "A snapshot; ageing trend not available."],
        ["Ageing index", "Single year, Valencia province only", "Municipality", "Cannot be used nationally."],
        ["INE water indicators", "2018-2024", "Autonomous community, yearly", "Good history, coarse territory."],
        ["Reservoirs", "One weekly snapshot (24 Nov 2026)", "Reservoir / province", "No history: drought trend cannot be computed."],
        ["Land price", "2004-2026 quarterly; 2021-2025 yearly by province", "Province / region",
         "The longest series in the project."],
        ["Telecom (CNMC)", "2007-2025 (fibre and 5G from 2021)", "Province, yearly", "Fibre and 5G history is only five years."],
        ["Existing data centers, IXP nodes", "Current list", "Point", "No opening dates, so no history."],
    ])
    doc.add_heading("Why it matters and how it is handled", 2)
    bullets(doc, [
        "Demography is the clearest case: INE tables for municipalities were only available for 2024-2025 (and "
        "single years for studies and age), so indicators such as 'population evolution' or 'ageing trend' "
        "required by the brief cannot be computed robustly from the data collected so far.",
        "No values were invented to fill missing years. Gaps are kept as missing and each affected variable is "
        "labelled in the data-quality section of the app.",
        "Models in Phase 5 will use the long series where they exist (electricity, land price, telecom) and "
        "treat the single-year snapshots as static territorial features.",
        "Possible improvements (tracked as issues): download earlier INE population years (Padron series), a "
        "multi-year reservoir history from MITECO, and a real unemployment series.",
        "If a series cannot be obtained, the brief allows justified synthetic data; any such use will be "
        "documented with its assumption and origin.",
    ])


def chat_estudios(doc, tabla, bullets):
    """Sección 10: primer prototipo conversacional (regla sí/no sobre estudios superiores)."""
    doc.add_heading("10. First conversational prototype: higher-education yes/no assistant", 1)
    doc.add_heading("What was done", 2)
    bullets(doc, [
        "A deliberately simple rule-based model (app/modelo_estudios.py) answers one question: does this "
        "municipality have a high share of people with higher education? The answer is yes, no or no data.",
        "A basic ChatGPT-style chat window (app/chat_estudios.py, Streamlit) keeps asking the same question - "
        "which municipality? - and shows the answer with the figures behind it.",
        "The chat reuses the ChatbotService already present in chatbot_template for greetings, goodbyes and help, "
        "without modifying it; everything else is interpreted as a municipality name.",
    ])
    doc.add_heading("How the rule works and why", 2)
    bullets(doc, [
        "Rule: 'yes' if the municipality's percentage of population with higher education is above the national "
        "MEDIAN (about 25.0 %, computed over the ~4,100 municipalities with data).",
        "Median instead of mean: the median is the middle value, so 'above it' means 'in the upper half of "
        "municipalities'. It is not pulled by a few extreme cases (the maximum is 64.6 %), is easy to explain, "
        "and stays valid if the data change. (Mean 26.7 % versus median 25.0 %: close here, but the median is the safe choice.)",
        "No training is involved: it is a transparent rule, so every answer can be justified with the municipality "
        "value, the threshold and its percentile.",
        "Three outcomes, not two: 'no data' is returned for municipalities without INE education figures, and "
        "homonymous names (for example Cabanes in Castellon and Girona) trigger a question asking for the province.",
        "Names are matched ignoring accents and case, in either language of bilingual names (Alicante / Alacant), "
        "with close-match suggestions for typos.",
    ])
    doc.add_heading("Why reuse chatbot_template", 2)
    bullets(doc, [
        "It already defines the conversation contract (message in, reply plus intent out) that the team's chatbot "
        "will use, so the new function plugs in without changing how the bot is called.",
        "The query logic is a pure Python function returning a dictionary, so it can be called from the "
        "Streamlit chat, from the template's FastAPI endpoint or from a Telegram/WhatsApp hook.",
        "This is the pattern for Phase 6: one small function per question (water risk, fibre, energy) that the "
        "chatbot calls once it has gathered the inputs it needs.",
    ])
    doc.add_paragraph("Limitations: the rule says nothing about whether a municipality is suitable for a data center; "
                      "it only describes talent availability, a secondary criterion. Education data exist for about "
                      "half of the municipalities.")
