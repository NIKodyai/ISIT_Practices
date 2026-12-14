@echo off
setlocal
cd /d "%~dp0"
title HandwritingAI 5.0

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python environment not found.
    pause
    exit /b 1
)

set "PYTHON=%~dp0.venv\Scripts\python.exe"

"%PYTHON%" -c "import numpy, torch, flask, PIL" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    "%PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Installation failed.
        pause
        exit /b 1
    )
)

if not exist "number_crnn.pt" (
    echo Model not found. Run train.bat first.
    pause
    exit /b 1
)

cls
"%PYTHON%" app.py
pause