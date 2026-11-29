@echo off
title MediCost Lab
set "PY_EXE=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
cd /d "%~dp0"
"%PY_EXE%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
pause
