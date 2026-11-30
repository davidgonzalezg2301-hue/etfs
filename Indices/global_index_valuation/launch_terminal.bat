@echo off
setlocal enabledelayedexpansion
title "Global Index and ETF Quantitative Terminal"

cd /d "%~dp0"

if "%1"=="--debug" goto FOREGROUND

:: Lanzamiento en segundo plano 100% invisible sin ventana de consola
wscript "%~dp0launch_silent.vbs"
exit /b 0

:FOREGROUND
echo ====================================================================
echo   GLOBAL QUANTITATIVE TERMINAL - MODO CONSOLA / DEBUG
echo ====================================================================
python -m streamlit run app.py --server.port 8504 --server.headless true
