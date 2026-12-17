"""Chat básico estilo ChatGPT: "¿Tiene este municipio muchos estudios superiores?".

Qué hace
    Muestra una conversación. El asistente repite siempre la misma pregunta ("¿De qué municipio quieres saber...?")
    y responde sí / no / sin datos con `modelo_estudios.responder`.
    Para saludos, despedidas y ayuda REUTILIZA el `ChatbotService` de chatbot_template (sin modificarlo).

Cómo ejecutarlo (desde la raíz del proyecto)
    .venv\\Scripts\\streamlit.exe run app/chat_estudios.py
"""
import importlib.util
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from modelo_estudios import cargar, responder  # noqa: E402

PREGUNTA = "Which municipality do you want to check: does it have a lot of higher education?"
# El ChatbotService del template contesta en español y solo reconoce palabras en español: se reconocen también las inglesas
# y los textos de saludo y despedida se muestran en inglés (según la intención detectada, sin tocar el template).
TEXTOS_INTENCION = {"saludo": "Hello! How can I help you?", "despedida": "See you later!"}
PALABRAS_EN = {"saludo": {"hello", "hi", "hey"}, "despedida": {"bye", "goodbye"}, "ayuda": {"help"}}
SERVICIO = ROOT / "chatbot_template" / "chatbot_template" / "chatbot" / "service.py"


@st.cache_resource
def servicio_base():
    """Carga ChatbotService del template por ruta de fichero (evita importar el paquete entero y sus dependencias)."""
    if not SERVICIO.exists():
        return None
    spec = importlib.util.spec_from_file_location("template_service", SERVICIO)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["template_service"] = mod  # necesario para que @dataclass resuelva el módulo
    spec.loader.exec_module(mod)
    return mod.ChatbotService()


def _intencion_en(texto: str) -> str | None:
    """Intención (saludo/despedida/ayuda) si el texto trae una palabra inglesa de las habituales; None si no."""
    palabras = set(re.findall(r"[a-z']+", texto.lower()))
    for intencion, claves in PALABRAS_EN.items():
        if palabras & claves:
            return intencion
    return None


def contestar(texto: str) -> str:
    """Primero las reglas del template (hola/adiós/ayuda) o las palabras inglesas; si no encajan, se interpreta como nombre de municipio."""
    intencion = _intencion_en(texto)
    base = servicio_base()
    if intencion is None and base is not None:
        intencion = base.reply(texto).intent
    if intencion in TEXTOS_INTENCION:
        return f"{TEXTOS_INTENCION[intencion]}\n\n{PREGUNTA}"
    if intencion == "ayuda":
        return ("Tell me the name of a municipality in Spain and I will tell you whether it has **a lot of higher education** "
                "(more than the median of the municipalities). If several share the same name, add the province: "
                "*Cabanes, Girona*.\n\n" + PREGUNTA)
    return responder(texto)["mensaje"] + "\n\n" + PREGUNTA


st.set_page_config(page_title="Higher education chat", page_icon="💬")
st.title("💬 Does it have a lot of higher education?")
_, umbral = cargar()
st.caption(f"Rule: “yes” if the % of the population with higher education is above the national median ({umbral:.1f}%). "
           "INE 2024 data (≈4,100 municipalities). It is not machine learning: it is a transparent rule.")

if "mensajes" not in st.session_state:
    st.session_state.mensajes = [{"role": "assistant", "content": "Hello! " + PREGUNTA}]
for m in st.session_state.mensajes:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if texto := st.chat_input("Type a municipality (e.g. Alcobendas)"):
    st.session_state.mensajes.append({"role": "user", "content": texto})
    with st.chat_message("user"):
        st.markdown(texto)
    respuesta = contestar(texto)
    st.session_state.mensajes.append({"role": "assistant", "content": respuesta})
    with st.chat_message("assistant"):
        st.markdown(respuesta)
