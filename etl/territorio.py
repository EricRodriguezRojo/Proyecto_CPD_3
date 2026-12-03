"""
Tabla maestra de municipios (clave INE de 5 dígitos) y utilidades de cruce territorial.

Entrada  : data/raw/territorio/ine_diccionario_municipios_2026.xlsx  (INE, 1-ene-2026, 8.132 municipios)
           data/clean/parquet/demografia/poblacion_municipio.parquet (para enlazar los nombres del INE)
Salida   : data/clean/{csv,parquet}/territorio/municipios_maestra.*   (1 fila por municipio)
           data/clean/{csv,parquet}/territorio/provincias_maestra.*   (52 provincias + CCAA)
           data/clean/{csv,parquet}/territorio/demografia_enlace_municipio.*  (nombre INE-demografía -> cod_ine)

Qué resuelve: cada fuente nombra los lugares de forma distinta (municipio sin código, provincia en
mayúsculas, 'Coruña, A', 'Palmas (Las)'...). Esta tabla da una clave única (cod_ine = CPRO+CMUN) para
unir todo. Los nombres homónimos (ej. Arroyomolinos) no se pueden asignar con seguridad: se marcan
como 'ambiguo' y no entran en el Data Warehouse.

Ejecutar desde la raíz:   python etl/territorio.py
Requiere: pandas, pyarrow, openpyxl
"""
import difflib
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limpieza_datasets import PROVINCIAS, guardar  # noqa: E402  (reutiliza nombres y escritura CSV+Parquet)

ROOT = Path(__file__).resolve().parents[1]
DICC = ROOT / "data" / "raw" / "territorio" / "ine_diccionario_municipios_2026.xlsx"

CCAA = {"01": "Andalucía", "02": "Aragón", "03": "Asturias", "04": "Illes Balears", "05": "Canarias",
        "06": "Cantabria", "07": "Castilla y León", "08": "Castilla-La Mancha", "09": "Cataluña",
        "10": "Comunitat Valenciana", "11": "Extremadura", "12": "Galicia", "13": "Madrid",
        "14": "Murcia", "15": "Navarra", "16": "País Vasco", "17": "La Rioja", "18": "Ceuta", "19": "Melilla"}

# Variantes de nombre de provincia que aparecen en las distintas fuentes -> código INE de provincia
ALIAS_PROVINCIA = {
    "araba/alava": "01", "alava": "01", "alicante/alacant": "03", "alacant": "03", "baleares": "07",
    "illes balears": "07", "balears, illes": "07", "balears (illes)": "07", "castellon/castello": "12",
    "castello": "12", "coruna, a": "15", "coruna (a)": "15", "la coruna": "15", "guipuzcoa": "20",
    "vizcaya": "48", "rioja, la": "26", "rioja (la)": "26", "palmas, las": "35", "palmas (las)": "35",
    "sta. cruz de tenerife": "38", "valencia/valencia": "46", "valencia": "46", "orense": "32",
    "gerona": "17", "lerida": "25", "asturias (principado de)": "33", "asturias (principado de )": "33", "madrid (comunidad de)": "28",
    "murcia (region de)": "30", "navarra (comunidad foral de)": "31",
}


# Municipios que el INE ha renombrado: el fichero de demografía trae el nombre antiguo.
# Solo se incluyen cambios de nombre seguros; 'Candín' y 'Masarac' quedan sin enlazar (se documenta).
ALIAS_MUNICIPIO = {"alfarp": "alfarb", "bisbal de falset, la": "bisbal de montsant, la",
                   "castell-platja d'aro": "castell d'aro, platja d'aro i s'agaro",
                   "goni": "gonerri",
                   "noain (valle de elorz)/noain (elortzibar)": "valle de elorz/elortzibar"}


def normalizar(s) -> str:
    """Minúsculas, sin tildes, sin espacios sobrantes (para comparar nombres de distintas fuentes)."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.lower().strip())


_NOMBRE_A_COD = {normalizar(v): k for k, v in PROVINCIAS.items()} | ALIAS_PROVINCIA


def cod_provincia(serie: pd.Series) -> pd.Series:
    """Convierte nombres de provincia (cualquier variante) en código INE de 2 dígitos; NaN si no se reconoce."""
    return serie.map(lambda x: _NOMBRE_A_COD.get(normalizar(x)))


def cargar_diccionario() -> pd.DataFrame:
    """Lee el diccionario oficial del INE (dos filas de cabecera) y construye cod_ine = provincia + municipio."""
    x = pd.read_excel(DICC, header=1, dtype=str).dropna(subset=["NOMBRE"])
    x["cod_ine"] = x["CPRO"] + x["CMUN"]
    return x.rename(columns={"CPRO": "cod_provincia", "CODAUTO": "cod_ccaa", "NOMBRE": "municipio"})[
        ["cod_ine", "municipio", "cod_provincia", "cod_ccaa"]]


def tabla_maestra() -> pd.DataFrame:
    """Municipios + nombre de provincia y comunidad + marca de homonimia."""
    m = cargar_diccionario()
    m["provincia"] = m["cod_provincia"].map(PROVINCIAS)
    m["ccaa"] = m["cod_ccaa"].map(CCAA)
    m["nombre_norm"] = m["municipio"].map(normalizar)
    m["homonimo"] = m.duplicated("nombre_norm", keep=False)   # mismo nombre en varias provincias
    return m


def enlazar_demografia(m: pd.DataFrame) -> pd.DataFrame:
    """Asocia cada nombre de municipio de los ficheros INE de demografía con un cod_ine.

    Cascada: 1) nombre exacto  2) nombre normalizado  3) cada parte de un nombre bilingüe
    ('Atez/Atetz')  4) coincidencia aproximada única (difflib >= 0.85, para nombres antiguos).
    Resultado 'metodo' documenta cómo se asignó; los homónimos quedan como 'ambiguo' sin código.
    """
    nombres = pd.read_parquet(ROOT / "data/clean/parquet/demografia/poblacion_municipio.parquet",
                              columns=["municipio"])["municipio"].drop_duplicates().to_frame("nombre_ine")
    # índice nombre normalizado -> lista de códigos (también las partes bilingües)
    idx: dict[str, set] = {}
    for r in m.itertuples():
        for parte in {r.nombre_norm, *[normalizar(p) for p in r.municipio.split("/")]}:
            idx.setdefault(parte, set()).add(r.cod_ine)
    claves = list(idx)
    out = []
    for nombre in nombres["nombre_ine"]:
        n = normalizar(nombre)
        cods, metodo = idx.get(n), "exacto"
        if cods is None and n in ALIAS_MUNICIPIO:
            cods, metodo = idx.get(ALIAS_MUNICIPIO[n]), "alias_manual"
        if cods is None:
            for p in n.split("/"):
                if p in idx:
                    cods, metodo = idx[p], "parte_bilingue"
                    break
        if cods is None:
            cerca = difflib.get_close_matches(n, claves, n=2, cutoff=0.85)
            if len(cerca) >= 1 and (len(cerca) == 1 or
                                    difflib.SequenceMatcher(None, n, cerca[0]).ratio() > 0.93):
                cods, metodo = idx[cerca[0]], "aproximado"
        if cods is None:
            out.append((nombre, None, "sin_coincidencia"))
        elif len(cods) > 1:
            out.append((nombre, None, "ambiguo"))
        else:
            out.append((nombre, next(iter(cods)), metodo))
    return pd.DataFrame(out, columns=["nombre_ine", "cod_ine", "metodo"])


def main() -> None:
    m = tabla_maestra()
    enlace = enlazar_demografia(m)
    m["en_demografia_ine"] = m["cod_ine"].isin(enlace["cod_ine"].dropna())
    guardar(m.drop(columns="nombre_norm"), "territorio", "municipios_maestra", len(m))
    prov = (m.groupby(["cod_provincia", "provincia", "cod_ccaa", "ccaa"]).size().rename("n_municipios")
              .reset_index())
    guardar(prov, "territorio", "provincias_maestra", len(prov))
    guardar(enlace, "territorio", "demografia_enlace_municipio", len(enlace))
    print(enlace["metodo"].value_counts().to_string())
    print("Sin coincidencia:", enlace.loc[enlace.metodo == "sin_coincidencia", "nombre_ine"].tolist())
    print("Aproximados:", enlace.loc[enlace.metodo == "aproximado"].values.tolist())


if __name__ == "__main__":
    main()
