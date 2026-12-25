@echo off
rem Repoint the engine at this folder (it may have been moved).
call "%~dp0app\ensure_venv.cmd" || (pause & exit /b 1)
rem ===== Opens the InkChange app window (no console) =====
cd /d "%~dp0"
set "PYDIR=%~dp0venv\Scripts"

if not exist "%PYDIR%\python.exe" (
  echo Some files are missing.
  echo Unzip the whole download again, then try once more.
  echo.
  pause
  exit /b 1
)

rem One-time: make sure the drag-and-drop package is present (silent).
"%PYDIR%\python.exe" -c "import tkinterdnd2" 2>nul || "%PYDIR%\python.exe" -m pip install tkinterdnd2 >nul 2>&1

rem Launch the windowed app with pythonw so there's NO black console window.
start "" "%PYDIR%\pythonw.exe" "%~dp0app\manga_gui.py"
