@echo off
rem ==================================================================
rem  Keeps the engine's Python environment pointed at THIS folder.
rem
rem  A Python venv stores the full path of the Python it was built from
rem  (in venv\pyvenv.cfg). Move or rename the folder and it breaks with
rem  "No Python at ...". So every launcher calls this first: it rewrites
rem  that file from wherever the folder is right now, using the Python
rem  bundled in runtime\python. Nothing outside this folder is needed.
rem
rem  Safe to run any number of times. Exit code 1 = something missing.
rem ==================================================================
setlocal EnableDelayedExpansion
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
set "RT=!ROOT!\runtime\python"
set "VENV=!ROOT!\venv"
set "CFG=!VENV!\pyvenv.cfg"

if not exist "!RT!\python.exe" (
  echo [ensure_venv] The bundled Python is missing: "!RT!\python.exe"
  echo [ensure_venv] Restore the "runtime" folder from a backup.
  exit /b 1
)
if not exist "!VENV!\Scripts\python.exe" (
  echo [ensure_venv] The engine is not installed: "!VENV!"
  exit /b 1
)

rem Python reads this file as UTF-8. Without the switch a folder name with an
rem accent or Japanese letters (C:\Users\Jose with an accent) stops the app.
set "CP="
for /f "tokens=2 delims=:" %%C in ('chcp') do set "CP=%%C"
set "CP=!CP: =!"
set "CP=!CP:.=!"
chcp 65001 >nul
> "!CFG!" echo home = !RT!
>>"!CFG!" echo include-system-site-packages = false
>>"!CFG!" echo version = 3.12.12
>>"!CFG!" echo executable = !RT!\python.exe
>>"!CFG!" echo command = !RT!\python.exe -m venv !VENV!
if defined CP chcp !CP! >nul
exit /b 0
