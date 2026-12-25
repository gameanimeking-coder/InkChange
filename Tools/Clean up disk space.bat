@echo off
setlocal
title InkChange - Clean up disk space
for %%I in ("%~dp0..") do set "BASE=%%~fI"
echo ================================================================
echo   DISK CLEAN-UP  -  only things the app can rebuild
echo ================================================================
echo   * result\        erased pages kept for re-checks
echo   * __pycache__    rebuilt automatically
echo   * app\parity\out test results
echo.
choice /C YN /M "Delete these now"
if errorlevel 2 exit /b 0
if exist "%BASE%\result" rd /s /q "%BASE%\result"
if exist "%BASE%\app\parity\out" rd /s /q "%BASE%\app\parity\out"
for /d /r "%BASE%\app" %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d" >nul 2>&1
echo   Done.
pause
