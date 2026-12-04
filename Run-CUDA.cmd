@echo off
if not exist "%~dp0Run.cmd" goto missing_files
call "%~dp0Run.cmd" -Mode gpu -Device cuda %*
exit /b %ERRORLEVEL%

:missing_files
echo Right-click the ZIP and choose Extract All before running the app.
echo Open the extracted Chokepoint-Face folder, then run Run-CUDA.cmd.
pause
exit /b 1
