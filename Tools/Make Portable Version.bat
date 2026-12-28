@echo off
call "%~dp0..\app\ensure_venv.cmd" || (pause & exit /b 1)
setlocal
title InkChange - Build Portable Version
rem ===============================================================
rem  A copy to give to someone else: no settings, no keys, no pages.
rem  Left out: the built-in translators (Gemma 4, Qwen3.5). The app asks at
rem  its first start which one to download. All other models are in it.
rem  They unzip it and double-click "InkChange.bat".
rem ===============================================================
for %%I in ("%~dp0..") do set "BASE=%%~fI"
set "OUT=%BASE%\..\InkChange Portable"
if exist "%OUT%" (
  echo "%OUT%" exists already.
  echo Delete or rename it first, then run this again.
  pause & exit /b 1
)
echo Building at:  %OUT%   (about 2 GB, be patient)
"%BASE%\venv\Scripts\python.exe" -X utf8 "%BASE%\Tools\publish\publish.py" --manifest
for %%D in (app fonts models runtime venv) do robocopy "%BASE%\%%D" "%OUT%\%%D" /E /XD __pycache__ parity _manual _manual_one _preview_out translator "llama_before*" /XF *.log gui_settings.json _gui_config.json _gpt_config.json _timings.log _perf.json replay_page*.png glossary*.txt /NFL /NDL /NJH /NJS /NP >nul
robocopy "%BASE%\Tools" "%OUT%\Tools" /E /XD __pycache__ old dev publish /NFL /NDL /NJH /NJS /NP >nul
robocopy "%BASE%\licenses" "%OUT%\licenses" /E /NFL /NDL /NJH /NJS /NP >nul
for %%F in ("InkChange.bat" translate.bat "START HERE.txt" LICENSE THIRD-PARTY.md docs\DEVELOPERS.txt) do copy "%BASE%\%%~F" "%OUT%\" >nul
mkdir "%OUT%\pages" "%OUT%\output" 2>nul
echo Zipping...
pushd "%BASE%\.." >nul
rem Windows' own tar by full path: the one that comes with Git cannot make a zip.
"%SystemRoot%\System32\tar.exe" -a -c -f "InkChange Portable.zip" "InkChange Portable"
set "RC=%ERRORLEVEL%"
popd >nul
if not "%RC%"=="0" (
  echo Zipping failed. Nothing to share yet.
  pause & exit /b 1
)
echo.
echo   DONE.  Share:  %BASE%\..\InkChange Portable.zip
echo   (Your API keys were NOT included - each person adds their own.)
pause
