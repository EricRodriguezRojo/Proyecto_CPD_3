"""Modelo "dumb" (basado en una regla) que responde: ¿hay muchos estudios superiores en este municipio?

Qué hace
    Recibe el nombre de un municipio (texto libre) y devuelve sí / no / sin datos, comparando su % de
    población con estudios superiores con la MEDIANA de todos los municipios con dato.

Entrada
    data/warehouse/parquet/analytic_municipio_features.parquet (columna pct_estudios_superiores).

Salida
    Un diccionario (ver `responder`) fácil de convertir a JSON, para que lo use cualquier chatbot.

Cómo usarlo
    from modelo_estudios import responder
    responder("Alcobendas")            # {'estado': 'ok', 'respuesta': 'sí', ...}
    responder("Villanueva del Campillo, Ávila")
    Desde la raíz: .venv\\Scripts\\python.exe app/modelo_estudios.py "Alacant"

No es Machine Learning: no se entrena nada. Es una regla transparente con un umbral (la mediana).
"""
import difflib
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUTA = ROOT / "data" / "warehouse" / "parquet" / "analytic_municipio_features.parquet"


def normalizar(texto: str) -> str:
    """Minúsculas, sin acentos ni signos: 'Alacant/Alicante' -> 'alacant alicante'."""
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


@lru_cache(maxsize=1)
def cargar() -> tuple[pd.DataFrame, float]:
    """Lee la tabla analítica una sola vez y calcula el umbral (mediana nacional)."""
    df = pd.read_parquet(RUTA, columns=["cod_ine", "municipio", "provincia", "pct_estudios_superiores"])
    df["_nombre"] = df["municipio"].map(normalizar)
    # Nombres bilingües ("Alacant/Alicante"): se puede buscar por cualquiera de las dos partes.
    df["_partes"] = df["municipio"].map(lambda m: [normalizar(p) for p in str(m).split("/")] + [normalizar(m)])
    df["_prov"] = df["provincia"].map(normalizar)
    umbral = float(df["pct_estudios_superiores"].median())  # mediana de los municipios con dato
    return df, umbral


def _separar_provincia(texto: str) -> tuple[str, str | None]:
    """'Villanueva del Campillo, Ávila' o '... (Ávila)' -> (nombre, provincia)."""
    m = re.match(r"^(.*?)\s*(?:,|\()\s*([^,()]+?)\s*\)?$", texto.strip())
    return (m.group(1), m.group(2)) if m else (texto, None)


def buscar(texto: str) -> pd.DataFrame:
    """Devuelve las filas que coinciden con el texto (0, 1 o varias si hay homónimos)."""
    df, _ = cargar()
    nombre, prov = _separar_provincia(texto)
    n = normalizar(nombre)
    hit = df[df["_partes"].map(lambda p: n in p)]
    if prov and len(hit) > 1:
        hit = hit[hit["_prov"] == normalizar(prov)] if (hit["_prov"] == normalizar(prov)).any() else hit
    return hit


def responder(texto: str) -> dict:
    """Responde sí/no/sin datos. Estados: ok, sin_datos, ambiguo, no_encontrado."""
    df, umbral = cargar()
    hit = buscar(texto)
    if hit.empty:
        sug = difflib.get_close_matches(normalizar(_separar_provincia(texto)[0]), df["_nombre"].tolist(), n=3, cutoff=0.7)
        nombres = df[df["_nombre"].isin(sug)]["municipio"].drop_duplicates().tolist()
        return {"estado": "no_encontrado", "sugerencias": nombres,
                "mensaje": "No encuentro ese municipio." + (f" ¿Quizá {', '.join(nombres)}?" if nombres else "")}
    if len(hit) > 1:
        opciones = [f"{r.municipio} ({r.provincia})" for r in hit.itertuples()]
        return {"estado": "ambiguo", "opciones": opciones,
                "mensaje": "Hay varios municipios con ese nombre: " + "; ".join(opciones) + ". ¿Cuál?"}
    r = hit.iloc[0]
    base = {"municipio": r.municipio, "provincia": r.provincia, "cod_ine": r.cod_ine, "umbral_mediana_pct": round(umbral, 1)}
    if pd.isna(r.pct_estudios_superiores):
        return {**base, "estado": "sin_datos",
                "mensaje": f"No tengo datos de estudios superiores de {r.municipio} ({r.provincia}): "
                           "el INE solo los publica para unos 4.100 municipios."}
    pct = float(r.pct_estudios_superiores)
    # Percentil: % de municipios con dato que tienen menos estudios superiores que éste.
    percentil = round(float((df["pct_estudios_superiores"].dropna() < pct).mean() * 100))
    si = pct > umbral
    return {**base, "estado": "ok", "respuesta": "sí" if si else "no", "pct_estudios_superiores": round(pct, 1),
            "percentil": percentil,
            "mensaje": (f"{'Sí' if si else 'No'}: en {r.municipio} ({r.provincia}) el {pct:.1f} % de la población tiene "
                        f"estudios superiores, {'por encima' if si else 'por debajo'} de la mediana nacional "
                        f"({umbral:.1f} %). Está en el percentil {percentil}.")}


if __name__ == "__main__":
    print(json.dumps(responder(" ".join(sys.argv[1:]) or "Alcobendas"), ensure_ascii=False, indent=2))
