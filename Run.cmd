@echo off
setlocal
if not exist "%~dp0scripts\run_windows.ps1" goto missing_files
if not exist "%~dp0scripts\bootstrap_windows.ps1" goto missing_files
if not exist "%~dp0scripts\bootstrap_downloads.json" goto missing_files
if not exist "%~dp0pyproject.toml" goto missing_files
if not exist "%~dp0src\chokepoint\__init__.py" goto missing_files
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_windows.ps1" %*
set "CHOKEPOINT_RUN_EXIT=%ERRORLEVEL%"
if not "%CHOKEPOINT_RUN_EXIT%"=="0" pause
exit /b %CHOKEPOINT_RUN_EXIT%

:missing_files
echo.
echo The complete project folder is missing beside Run.cmd.
echo If you opened Run.cmd inside the ZIP, Windows extracted only this launcher.
echo.
echo 1. Close this window. Right-click the ZIP and choose Extract All.
echo 2. Open the extracted Chokepoint-Face folder.
echo 3. Run Run.cmd from that folder. It downloads its runtime on first use.
echo Setup.cmd can also prepare the runtime separately.
echo Keep the scripts, src, models and other project files together.
echo.
pause
exit /b 1
