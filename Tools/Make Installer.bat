@echo off
setlocal
title Build the installer
rem ===============================================================
rem  Makes "InkChange Setup.exe" beside this folder.
rem  Needs Inno Setup 6.4 or newer (free: jrsoftware.org).
rem  Not in it: settings, keys, pages, and the 5.4 GB translator,
rem  which the installer or the app downloads.
rem ===============================================================
for %%I in ("%~dp0..") do set "BASE=%%~fI"
set "ISCC="
for %%P in ("%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" "%ProgramFiles%\Inno Setup 6\ISCC.exe") do if exist %%P set "ISCC=%%~P"
if not defined ISCC (
  echo Inno Setup 6 is not installed. Get it from https://jrsoftware.org/isdl.php
  pause & exit /b 1
)
"%BASE%\venv\Scripts\python.exe" -X utf8 "%BASE%\Tools\publish\publish.py" --manifest >"%TEMP%\inkchange_version.txt"
set /p VER=<"%TEMP%\inkchange_version.txt"
"%ISCC%" /DVersion=%VER% /Qp "%BASE%\Tools\installer\installer.iss" %*
if errorlevel 1 (echo. & echo Something went wrong. & pause & exit /b 1)
echo.
echo DONE: "%BASE%\..\InkChange Setup.exe"
if not defined MT_NOPAUSE pause
