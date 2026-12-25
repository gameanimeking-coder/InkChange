@echo off
setlocal
title InkChange - Reinstall packages
rem ==== Rebuilds the "venv" folder. Needs internet; a Backup does not. ====
for %%I in ("%~dp0..") do set "BASE=%%~fI"
set "RT=%BASE%\runtime\python"
if not exist "%RT%\python.exe" (
  echo The bundled Python is missing: "%RT%\python.exe"
  echo Copy the "runtime" folder back from your backup first.
  pause & exit /b 1
)
echo Creating the Python environment...
"%RT%\python.exe" -m venv --clear "%BASE%\venv"
"%BASE%\venv\Scripts\python.exe" -m pip install --find-links "%BASE%\app\wheels" -r "%BASE%\app\requirements.txt"
if errorlevel 1 (
  echo.
  echo   Some packages did not install - see above. If this keeps failing,
  echo   copy the "venv" folder back from a backup instead.
  pause & exit /b 1
)
echo   DONE. Double-click "InkChange.bat" to run.
pause
