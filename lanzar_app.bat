@echo off
REM Abre el explorador de datos del Proyecto 3 (Streamlit)
cd /d "%~dp0"
".venv\Scripts\streamlit.exe" run app\streamlit_app.py
