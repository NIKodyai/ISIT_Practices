@echo off
chcp 65001 >nul
cd /d "%~dp0"
title HandwritingAI - Training

echo ====================================
echo       HandwritingAI 5.0
echo       MODEL TRAINING
echo ====================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found.
    echo Please run setup_windows.bat first.
    echo.
    pause
    exit /b 1
)

set "PYTHON=%~dp0.venv\Scripts\python.exe"

echo Checking Python...
"%PYTHON%" --version

echo.
echo Checking dependencies...
"%PYTHON%" -c "import numpy, torch, flask, PIL"

if errorlevel 1 (
    echo Installing dependencies...
    "%PYTHON%" -m pip install -r requirements.txt
)

if errorlevel 1 (
    echo Dependency installation failed!
    pause
    exit /b 1
)

echo.
echo Starting model training...
echo.

"%PYTHON%" train.py

if errorlevel 1 (
    echo.
    echo TRAINING FAILED!
    pause
    exit /b 1
)

echo.
echo TRAINING COMPLETED!
pause