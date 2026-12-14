@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ==========================================
echo HandwritingAI
echo ==========================================
echo.

if not exist ".venv\Scripts\python.exe" goto no_venv

set "PYTHON=%~dp0.venv\Scripts\python.exe"

echo Proveryaem biblioteki...
"%PYTHON%" -c "import numpy, torch, flask, PIL"
if errorlevel 1 goto install_requirements
goto run_training

:install_requirements
echo Установка зависимости...
"%PYTHON%" -m pip install --upgrade pip
if errorlevel 1 goto failed

"%PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo Повторная проверка...
"%PYTHON%" -c "import numpy, torch, flask, PIL"
if errorlevel 1 goto failed

:run_training
echo.
echo Запуск обучения...
"%PYTHON%" train.py
if errorlevel 1 goto failed

echo.
echo Обучение завершено!
pause
exit /b 0

:no_venv
echo Не найдено окружение .venv.
echo Сначало запустите setup_windows.bat.
pause
exit /b 1

:failed
echo.
echo Ошибка! Прокрутите окно выше.
pause
exit /b 1