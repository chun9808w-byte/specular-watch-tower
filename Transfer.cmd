@echo off
setlocal
if not exist "%~dp0scripts\transfer_windows.ps1" goto missing_files
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\transfer_windows.ps1" %*
set "CHOKEPOINT_TRANSFER_EXIT=%ERRORLEVEL%"
pause
exit /b %CHOKEPOINT_TRANSFER_EXIT%

:missing_files
echo Right-click the ZIP and choose Extract All. Run Transfer.cmd from the complete extracted folder.
pause
exit /b 1
