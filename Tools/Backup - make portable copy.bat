@echo off
call "%~dp0..\app\ensure_venv.cmd"
setlocal
title InkChange - Backup
rem ==== A complete copy of the app. It runs from wherever you put it. ====
for %%I in ("%~dp0..") do set "BASE=%%~fI"
for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set "STAMP=%%d"
set "DEST=%BASE%\..\InkChange-Backup-%STAMP%"
echo ============================================================
echo   BACKUP  -  saving to:
echo     %DEST%
echo   Everything is included: app, engine, AI models, Python and
echo   all packages (about 3 GB). Your settings file holds your API
echo   keys, so keep the backup private.
echo ============================================================
echo.
robocopy "%BASE%" "%DEST%" /E /XD "%BASE%\output" "%BASE%\pages" "%BASE%\result" "%BASE%\app\parity\out" __pycache__ /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (
  echo   Something could not be copied. Is the drive full?
  pause & exit /b 1
)
echo   DONE. To use it: open that folder, double-click "InkChange.bat".
echo   No install and no internet needed.
pause
