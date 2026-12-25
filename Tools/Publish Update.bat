@echo off
setlocal
title Publish an update of InkChange
for %%I in ("%~dp0..") do set "BASE=%%~fI"
echo.
echo   A quick update: tests everything, then sends the changed files to GitHub.
echo   Everyone gets it with one click. For new models or packages use --full.
echo.
set /p "NEWS=  What is new (one line): "
if not defined NEWS exit /b 1
"%BASE%\venv\Scripts\python.exe" -X utf8 "%BASE%\Tools\publish\publish.py" "%NEWS%" %*
echo.
pause
