@echo off
setlocal
if not exist "%~dp0scripts\setup_windows.ps1" goto missing_files
if not exist "%~dp0scripts\bootstrap_windows.ps1" goto missing_files
if not exist "%~dp0scripts\bootstrap_downloads.json" goto missing_files
if not exist "%~dp0pyproject.toml" goto missing_files
if not exist "%~dp0src\chokepoint\__init__.py" goto missing_files
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1" %*
set "CHOKEPOINT_SETUP_EXIT=%ERRORLEVEL%"
if not "%CHOKEPOINT_SETUP_EXIT%"=="0" echo Setup did not finish. See the message above and START_HERE.md.
pause
exit /b %CHOKEPOINT_SETUP_EXIT%

:missing_files
echo.
echo The complete project folder is missing beside Setup.cmd.
echo If you opened Setup.cmd inside the ZIP, Windows extracted only this launcher.
echo.
echo 1. Close this window. Right-click the ZIP and choose Extract All.
echo 2. Open the extracted Chokepoint-Face folder.
echo 3. Run Setup.cmd once, then Run.cmd from that folder.
echo Keep the scripts, src, models and other project files together.
echo.
pause
exit /b 1
