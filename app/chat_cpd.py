"""
Asistente conversacional del simulador de CPD - interfaz Streamlit (Fase 5 · Paso 6d).

Qué hace : muestra el chat con `modelos/asistente_cpd.py`: el asistente pregunta lo mínimo (potencia, refrigeración, eficiencia, inversión),
           recomienda provincias y contesta preguntas de seguimiento (agua, rentabilidad, electricidad, demanda a 10 años, entorno...).
           Es un asistente de reglas: no usa ningún modelo de lenguaje externo ni claves de API.
           Suelto (`solo=True`) enseña SOLO el chat: sin barra lateral ni menús; los ejemplos aparecen dentro de la conversación
           hasta que el usuario escribe su primer mensaje, y arriba hay un botón para empezar de nuevo.
           Idioma: arriba hay un selector English / Español. Al cambiarlo, la conversación se vuelve a calcular en el otro idioma (las
           respuestas del usuario se conservan). Idioma inicial: inglés, o el de la variable de entorno CPD_IDIOMA («en»/«es»), o el de la
           dirección con `?lang=es`.
Entrada  : texto escrito en el chat (la lógica está en modelos/asistente_cpd.py)
Ejecutar : suelto, solo el chat:  .venv\\Scripts\\streamlit.exe run app/chat_cpd.py   (o lanzar_asistente.bat)
           o como pantalla de inicio de la app principal (streamlit run app/streamlit_app.py): abre en el chat y la barra lateral va plegada
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modelos"))
sys.path.insert(0, str(Path(__file__).resolve().parent))          # para importar idioma_app también desde las pruebas
import idioma_app as ia  # noqa: E402  (idioma compartido por todas las pantallas)
from asistente_cpd import Asistente  # noqa: E402

EJEMPLOS_ES = [
    "Quiero un centro de datos de 30 MW con refrigeración por aire, PUE 1,3 y 300 millones",
    "Un centro de datos de 20 MW con refrigeración evaporativa",
    "Uno pequeño, de 5 MW, con refrigeración por inmersión",
    "Uno muy grande: 80 MW, aire, 120 Gbps de tráfico y 60 % de energía renovable",
    "Por curiosidad: ¿cuál es la peor provincia para montar un centro de datos?",
]
EJEMPLOS_EN = [
    "I want a 30 MW data center with air cooling, PUE 1.3 and 300 million",
    "A 20 MW data center with evaporative cooling",
    "A small one, 5 MW, with immersion cooling",
    "A very large one: 80 MW, air, 120 Gbps of traffic and 60% renewable energy",
    "Out of curiosity: which is the worst province to set up a data center?",
]
EJEMPLOS = EJEMPLOS_EN                       # (se mantiene el nombre antiguo: lo usan las pruebas y la documentación)

# Textos de la pantalla (los de las respuestas del asistente están en modelos/asistente_cpd.py)
TEXTOS = {
    "en": {"titulo": "💬 Where should I install my data center?", "nuevo": "🔄 Start again",
           "ayuda_nuevo": "Clears the conversation and starts over with another data center",
           "ejemplos": "Type below or try an example:", "entrada": "Type your answer or question here…", "calculando": "Calculating…",
           "cambiando": "Switching language…", "idioma": "Language", "pagina": "Data center assistant"},
    "es": {"titulo": "💬 ¿Dónde debería instalar mi centro de datos?", "nuevo": "🔄 Empezar de nuevo",
           "ayuda_nuevo": "Borra la conversación y empieza otra vez con otro centro de datos",
           "ejemplos": "Escribe abajo o prueba un ejemplo:", "entrada": "Escribe aquí tu respuesta o pregunta…", "calculando": "Calculando…",
           "cambiando": "Cambiando de idioma…", "idioma": "Idioma", "pagina": "Asistente de centros de datos"},
}


def _nuevo_asistente(idioma: str, mensajes_usuario: tuple[str, ...] = ()) -> None:
    """Crea el asistente en `idioma` y, si ya había conversación, la reproduce con los mismos mensajes del usuario (así lo ya
    preguntado aparece en el idioma nuevo)."""
    a = Asistente(idioma=idioma)
    mensajes = [{"role": "assistant", "content": a.saludo().texto, "tabla": None}]
    for texto in mensajes_usuario:
        r = a.responder(texto)
        mensajes += [{"role": "user", "content": texto, "tabla": None}, {"role": "assistant", "content": r.texto, "tabla": r.tabla}]
    st.session_state.asistente, st.session_state.mensajes = a, mensajes


def _ocultar_barra_lateral() -> None:
    """Quita la barra lateral y su botón de abrir: en modo «solo chat» no hace falta ningún menú."""
    st.markdown("<style>[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'], [data-testid='collapsedControl'] "
                "{display: none !important;}</style>", unsafe_allow_html=True)


def _centrar() -> None:
    """Estrecha la columna del chat (900 px) aunque la página sea ancha: un chat a todo el ancho se lee mal."""
    st.markdown("<style>[data-testid='stMainBlockContainer'], [data-testid='stBottomBlockContainer'] "
                "{max-width: 900px; margin-left: auto; margin-right: auto;}</style>", unsafe_allow_html=True)


def asistente(solo: bool = False) -> None:
    """Dibuja el chat. El estado (conversación y `Asistente`) vive en st.session_state.
    solo=True -> pantalla limpia con únicamente el chat (se usa al lanzar `app/chat_cpd.py` por separado)."""
    if solo:
        _ocultar_barra_lateral()
    _centrar()
    idioma = ia.idioma()                                       # el idioma vigente (lo cambia cualquiera de los conmutadores)
    if "asistente" not in st.session_state:
        _nuevo_asistente(idioma)
    elif st.session_state.asistente.idioma != idioma:          # el usuario ha cambiado de idioma: se rehace la conversación en el nuevo
        with st.spinner(TEXTOS[idioma]["cambiando"]):
            _nuevo_asistente(idioma, tuple(m["content"] for m in st.session_state.mensajes if m["role"] == "user"))
    tx = TEXTOS[idioma]

    cabecera, selector, nuevo = st.columns([4, 2, 2], vertical_alignment="center")
    cabecera.header(tx["titulo"])
    with selector:
        ia.selector("idioma_chat", tx["idioma"], label_visibility="collapsed")
    if nuevo.button(tx["nuevo"], width="stretch", help=tx["ayuda_nuevo"]):
        st.session_state.pop("asistente")
        st.rerun()

    for m in st.session_state.mensajes:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("tabla") is not None:
                st.dataframe(m["tabla"], hide_index=True, width="stretch")

    # Ejemplos: solo mientras el usuario no haya escrito nada (después estorban)
    zona_ejemplos = st.empty()
    if not any(m["role"] == "user" for m in st.session_state.mensajes):
        with zona_ejemplos.container():
            st.caption(tx["ejemplos"])
            for i, ej in enumerate(EJEMPLOS_ES if idioma == "es" else EJEMPLOS_EN):
                if st.button(ej, key=f"ej_{i}", width="stretch"):
                    st.session_state["pendiente"] = ej

    texto = st.chat_input(tx["entrada"]) or st.session_state.pop("pendiente", None)
    if texto:
        zona_ejemplos.empty()
        st.session_state.mensajes.append({"role": "user", "content": texto, "tabla": None})
        with st.chat_message("user"):
            st.markdown(texto)
        with st.chat_message("assistant"):
            with st.spinner(tx["calculando"]):
                r = st.session_state.asistente.responder(texto)
            st.markdown(r.texto)
            if r.tabla is not None:
                st.dataframe(r.tabla, hide_index=True, width="stretch")
        st.session_state.mensajes.append({"role": "assistant", "content": r.texto, "tabla": r.tabla})


if __name__ == "__main__":
    st.set_page_config(page_title=TEXTOS[ia.idioma()]["pagina"], page_icon="💬", initial_sidebar_state="collapsed")
    asistente(solo=True)
