@echo off
echo ==== Face Attendance System - Setup ====
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found on this PC.
    echo Install Python 3.11 from https://www.python.org/downloads/
    echo IMPORTANT: tick "Add Python to PATH" during install, then re-run this script.
    pause
    exit /b 1
)

if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate.bat

echo Installing dependencies (this can take a few minutes the first time)...
python -m pip install --upgrade pip
pip install -r requirements.txt

echo.
echo ==== Setup complete! ====
echo Double-click run.bat any time you want to start the app.
pause
