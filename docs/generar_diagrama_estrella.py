"""Dibuja el esquema en estrella del Data Warehouse -> docs/img/star_schema.png (lo usa el documento Word)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "img" / "star_schema.png"
fig, ax = plt.subplots(figsize=(13, 7.4)); ax.set_xlim(0, 13); ax.set_ylim(0, 8.4); ax.axis("off")
DIM, FACT, REF = "#d6e8f7", "#fbe3b5", "#e6e6e6"

def caja(x, y, w, h, titulo, lineas, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=color, ec="#333", lw=1.2, zorder=2))
    ax.text(x + w / 2, y + h - 0.18, titulo, ha="center", va="top", fontsize=10, weight="bold", zorder=3)
    ax.text(x + w / 2, y + h - 0.62, "\n".join(lineas), ha="center", va="top", fontsize=8.3, color="#222", zorder=3)

def flecha(a, b, rad=0.0):
    ax.annotate("", xy=b, xytext=a, zorder=1,
                arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.4, connectionstyle=f"arc3,rad={rad}"))

# --- row 1: dimensions
caja(0.3, 5.3, 3.4, 1.7, "dim_provincia", ["provincia_key (PK)", "provincia, ccaa (region)", "n_municipios"], DIM)
caja(4.8, 5.3, 3.4, 1.7, "dim_tiempo", ["tiempo_key (PK) = YYYYMMDD", "fecha, anio, trimestre, mes", "dia_semana, estacion (season)"], DIM)
caja(9.3, 5.3, 3.4, 1.7, "dim_municipio", ["municipio_key (PK)", "cod_ine (5-digit INE code)", "municipio, provincia_key (FK)"], DIM)
# --- row 2: facts
caja(0.3, 2.7, 3.4, 1.9, "fact_clima_provincia_mes, fact_suelo,\nfact_telecom, fact_agua", ["provincia_key (FK), tiempo_key (FK)", "temperature, humidity, wind, land EUR/m2,", "FTTH, 5G, reservoirs"], FACT)
caja(4.8, 2.7, 3.4, 1.9, "fact_energia_horaria", ["tiempo_key (FK), hora", "demand, wind, solar (MW)", "price (EUR/MWh)"], FACT)
caja(9.3, 2.7, 3.4, 1.9, "fact_demografia_municipio_anio", ["cod_ine, tiempo_key (FK)", "population, % women,", "% higher education"], FACT)
# --- row 3: reference tables
caja(0.3, 0.2, 3.4, 1.6, "dim_cpd_existente", ["72 data centers (PeeringDB)", "lat/lon, networks, provincia_key"], REF)
caja(4.8, 0.2, 3.4, 1.6, "analytic_municipio_features", ["1 row per municipality", "all indicators joined: ML / simulator"], "#d9f0d3")
caja(9.3, 0.2, 3.4, 1.6, "dim_ixp", ["18 Internet Exchange Points", "name, city, networks"], REF)

flecha((2.0, 4.6), (2.0, 5.3)); flecha((3.7, 4.2), (4.9, 5.35))
flecha((6.5, 4.6), (6.5, 5.3))
flecha((11.0, 4.6), (11.0, 5.3)); flecha((9.3, 4.2), (8.1, 5.35))
flecha((11.0, 7.05), (2.0, 7.05), rad=0.12)
ax.text(6.5, 8.35, "Data Warehouse - star schema", ha="center", fontsize=13, weight="bold")
ax.text(6.5, 2.1, "Blue = dimensions (describe)   Orange = facts (measure)   Arrows = JOIN on the key",
        ha="center", fontsize=9.3, style="italic", zorder=3)
fig.savefig(OUT, dpi=160, bbox_inches="tight")
