"""
Idioma de la web (inglés / español), compartido por todas las pantallas de la app Streamlit.

Qué hace : guarda el idioma elegido en `st.session_state["idioma_app"]`, ofrece `t(inglés, español)` para elegir el texto de cada pantalla,
           `selector(clave)` para dibujar el conmutador English / Español (se puede poner en varios sitios a la vez: todos se sincronizan)
           y `grafico(fig)` para pintar un gráfico de Plotly con el formato de números del idioma (1.234,5 frente a 1,234.5).
           El idioma de los textos que genera el motor (modelos/simulador.py) se activa con `with en_idioma(idioma()):` alrededor de cada página.
Idioma inicial : inglés, o el de `?lang=es` en la dirección, o el de la variable de entorno CPD_IDIOMA («en» / «es»).
Ejecutar : no se ejecuta solo; lo importan app/streamlit_app.py, app/chat_cpd.py y app/simulador_cpd.py.
"""
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modelos"))
from simulador import IDIOMA_POR_DEFECTO, IDIOMAS, en_idioma  # noqa: E402,F401  (se reexportan para las pantallas)

NOMBRE_IDIOMA = {"en": "English", "es": "Español"}
CLAVE = "idioma_app"                                        # el idioma vigente; los conmutadores son solo mandos que lo cambian


def _inicial() -> str:
    """`?lang=es` en la dirección, si no la variable CPD_IDIOMA, si no el idioma por defecto (inglés)."""
    for candidato in (st.query_params.get("lang"), os.environ.get("CPD_IDIOMA")):
        if candidato and candidato.lower()[:2] in IDIOMAS:
            return candidato.lower()[:2]
    return IDIOMA_POR_DEFECTO


def idioma() -> str:
    """Idioma vigente de la sesión ('en' o 'es')."""
    if CLAVE not in st.session_state:
        st.session_state[CLAVE] = _inicial()
    return st.session_state[CLAVE]


def t(en: str, es_: str) -> str:
    """Elige el texto según el idioma de la sesión: t('Water', 'Agua')."""
    return es_ if idioma() == "es" else en


def _sincronizar(clave: str) -> None:
    """Al pulsar un conmutador, su valor pasa a ser el idioma de la sesión (los demás conmutadores se ponen al día en la siguiente pasada)."""
    st.session_state[CLAVE] = st.session_state[clave]


def selector(clave: str, etiqueta: str = "Language / Idioma", **kw) -> None:
    """Conmutador English / Español. `clave` debe ser distinta en cada sitio donde se dibuje."""
    if st.session_state.get(clave) != idioma():            # otro conmutador ha cambiado el idioma: este se alinea antes de dibujarse
        st.session_state[clave] = idioma()
    st.radio(etiqueta, list(NOMBRE_IDIOMA), key=clave, format_func=NOMBRE_IDIOMA.get, horizontal=True, on_change=_sincronizar,
             args=(clave,), **kw)


def grafico(fig, **kw) -> None:
    """Pinta un gráfico de Plotly a todo el ancho con los separadores de miles y decimales del idioma activo."""
    fig.update_layout(separators=",." if idioma() == "es" else ".,")
    st.plotly_chart(fig, width="stretch", **kw)


def traducir_columnas(df, mapa_es: dict):
    """En español renombra las columnas del DataFrame con `mapa_es` (las que no estén en el mapa se quedan igual)."""
    return df.rename(columns=mapa_es) if idioma() == "es" else df
