@echo off
REM Abre el chat basico "tiene muchos estudios superiores?" (Streamlit)
cd /d "%~dp0"
".venv\Scripts\streamlit.exe" run app\chat_estudios.py
