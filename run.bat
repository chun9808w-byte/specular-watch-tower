@echo off
if not exist venv (
    echo Virtual environment not found.
    echo Please run setup.bat first ^(just once^).
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
python gui_app.py
pause
