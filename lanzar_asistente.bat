@echo off
REM Abre solo el chat del asistente de centros de datos (Streamlit), sin menus ni barra de herramientas
cd /d "%~dp0"
".venv\Scripts\streamlit.exe" run app\chat_cpd.py --client.toolbarMode minimal --browser.gatherUsageStats false
