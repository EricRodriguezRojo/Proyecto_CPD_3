"""Chat básico estilo ChatGPT: "¿Tiene este municipio muchos estudios superiores?".

Qué hace
    Muestra una conversación. El asistente repite siempre la misma pregunta ("¿De qué municipio quieres saber...?")
    y responde sí / no / sin datos con `modelo_estudios.responder`.
    Para saludos, despedidas y ayuda REUTILIZA el `ChatbotService` de chatbot_template (sin modificarlo).

Cómo ejecutarlo (desde la raíz del proyecto)
    .venv\\Scripts\\streamlit.exe run app/chat_estudios.py
"""
import importlib.util
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from modelo_estudios import cargar, responder  # noqa: E402

PREGUNTA = "¿De qué municipio quieres saber si tiene muchos estudios superiores?"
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


def contestar(texto: str) -> str:
    """Primero las reglas del template (hola/adiós/ayuda); si no encajan, se interpreta como nombre de municipio."""
    base = servicio_base()
    if base is not None:
        r = base.reply(texto)
        if r.intent in ("saludo", "despedida"):
            return f"{r.text}\n\n{PREGUNTA}"
        if r.intent == "ayuda":
            return ("Dime el nombre de un municipio de España y te digo si tiene **muchos estudios superiores** "
                    "(más que la mediana de los municipios). Si hay varios con el mismo nombre, añade la provincia: "
                    "*Cabanes, Girona*.\n\n" + PREGUNTA)
    return responder(texto)["mensaje"] + "\n\n" + PREGUNTA


st.set_page_config(page_title="Chat estudios superiores", page_icon="💬")
st.title("💬 ¿Tiene muchos estudios superiores?")
_, umbral = cargar()
st.caption(f"Regla: «sí» si el % de población con estudios superiores supera la mediana nacional ({umbral:.1f} %). "
           "Datos del INE 2024 (≈4.100 municipios). No es machine learning: es una regla transparente.")

if "mensajes" not in st.session_state:
    st.session_state.mensajes = [{"role": "assistant", "content": "¡Hola! " + PREGUNTA}]
for m in st.session_state.mensajes:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if texto := st.chat_input("Escribe un municipio (p. ej. Alcobendas)"):
    st.session_state.mensajes.append({"role": "user", "content": texto})
    with st.chat_message("user"):
        st.markdown(texto)
    respuesta = contestar(texto)
    st.session_state.mensajes.append({"role": "assistant", "content": respuesta})
    with st.chat_message("assistant"):
        st.markdown(respuesta)
