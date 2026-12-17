@echo off
REM Abre la aplicacion del Proyecto 3 (Streamlit): arranca en el chat del asistente; el simulador, el dashboard y los datos estan en la barra lateral
cd /d "%~dp0"
".venv\Scripts\streamlit.exe" run app\streamlit_app.py --client.toolbarMode minimal --browser.gatherUsageStats false
