@echo off
cd /d "%~dp0"
echo Specular Watch Tower - Setup
where python >nul 2>nul
if errorlevel 1 (
    echo Install Python 3.11 or 3.12 and tick Add Python to PATH.
    pause
    exit /b 1
)
if not exist venv (
    python -m venv venv
    if errorlevel 1 exit /b 1
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 exit /b 1
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation failed. Check the errors above.
    pause
    exit /b 1
)
echo Setup complete. Run run.bat to start.
pause
