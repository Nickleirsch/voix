@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [!] venv not found at "%~dp0venv". Create it first with:
    echo       python -m venv venv
    echo       venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

"venv\Scripts\python.exe" app.py
if errorlevel 1 (
    echo.
    echo [!] Voix exited with an error.
    pause
)
