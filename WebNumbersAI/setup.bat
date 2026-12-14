@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ==========================================
echo HandwritingAI
echo ==========================================
echo.

where py >nul 2>nul
if errorlevel 1 goto no_python

if exist ".venv\Scripts\python.exe" goto environment_ready

echo Создаем виртуальное окружение...
py -3.12 -m venv .venv
if errorlevel 1 goto environment_error

:environment_ready
echo Активируем виртуальное окружение...
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto install_error

echo.
echo Обновляем pip...
python -m pip install --upgrade pip
if errorlevel 1 goto install_error

echo.
echo Устанавливаем зависимости...
python -m pip install -r requirements.txt
if errorlevel 1 goto install_error

echo.
echo Установка успешно завершена.
echo Для первого обучения запустите train_windows.bat
echo Если модель number_crnn.pt уже есть, запустите start_windows.bat
echo.
pause
exit /b 0

:no_python
echo Ошибка: не найден Python Launcher py.
echo Установите Python 3.12 x64 s python.org
echo При установке отметьте Add Python to PATH.
echo.
pause
exit /b 1

:environment_error
echo Не удалось создать виртуальное окружение.
echo Проверьте, что установлен Python 3.12 x64.
echo.
pause
exit /b 1

:install_error
echo Ошибка установки зависимости.
echo Прокрутите окно выше, чтобы увидеть причину.
echo.
pause
exit /b 1
