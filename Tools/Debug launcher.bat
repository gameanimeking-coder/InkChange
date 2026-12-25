@echo off
rem Repoint the engine at this folder (it may have been moved).
call "%~dp0..\app\ensure_venv.cmd"
rem ==== Opens the app WITH a console so startup errors are visible. ====
for %%I in ("%~dp0..") do set "BASE=%%~fI"
set "PYDIR=%BASE%\venv\Scripts"

if not exist "%PYDIR%\python.exe" (
  echo The engine isn't installed yet. See START HERE.txt.
  echo (looked in: %PYDIR%)
  pause & exit /b 1
)

echo Starting the app (this window shows diagnostics if it fails to open)...
"%PYDIR%\python.exe" "%BASE%\app\manga_gui.py"
echo.
echo (App closed.) If it failed to open, copy the messages above to Claude.
pause
