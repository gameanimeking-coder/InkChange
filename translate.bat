@echo off
rem Repoint the engine at this folder (it may have been moved).
call "%~dp0app\ensure_venv.cmd"
setlocal enabledelayedexpansion
title InkChange
cd /d "%~dp0"
set "BASE=%~dp0"
set "PYEXE=%BASE%venv\Scripts\python.exe"
set "PAGES=%BASE%pages"
set "CONFIG=%BASE%app\config-jp-en.json"

echo ============================================
echo    INKCHANGE  (Japanese -^> English)
echo ============================================
echo.

if not exist "%PYEXE%" (
  echo The app doesn't look installed yet.
  echo Unzip the whole download again, then try once more.
  echo.
  pause
  exit /b 1
)

if not exist "%PAGES%" mkdir "%PAGES%"

rem --- check there is at least one image in the pages folder ---
set "HASIMG="
for %%F in ("%PAGES%\*.jpg" "%PAGES%\*.jpeg" "%PAGES%\*.png" "%PAGES%\*.webp" "%PAGES%\*.bmp" "%PAGES%\*.tif" "%PAGES%\*.tiff") do set "HASIMG=1"
if not defined HASIMG (
  echo No manga images found in the "pages" folder.
  echo I'll open it now - drop your pages in there, then double-click this again.
  start "" "%PAGES%"
  echo.
  pause
  exit /b 0
)

echo Translating every image in:
echo    %PAGES%
echo.
echo Please wait...
echo.

rem --- run from inside the project folder so Python can find the program ---
set "MT_LOSSLESS_WEBP=1"
set "MT_KEEP_ORIGINAL=1"
set "MT_TS_NOWM=1"
cd /d "%BASE%app"
:run
"%PYEXE%" -X utf8 -m mtengine local -i "%PAGES%" --config-file "%CONFIG%"
set "RC=%errorlevel%"
rem 5 = graphics card trouble: start again, finished pages are skipped
if "%RC%"=="5" (
  set "MT_PERF=baseline"
  goto :run
)

echo.
if "%RC%"=="0" (
  echo Done. Opening your translated pages...
  start "" "%BASE%pages-translated"
) else (
  echo Something went wrong ^(exit code %RC%^).
  echo The messages above say why. Please copy them if you report the problem.
)
echo.
pause
