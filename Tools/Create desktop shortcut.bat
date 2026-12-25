@echo off
rem ==== Puts a "InkChange" icon on your Desktop. ====
for %%I in ("%~dp0..") do set "BASE=%%~fI"
set "TARGET=%BASE%\InkChange.bat"
powershell -NoProfile -Command ^
  "$w=New-Object -ComObject WScript.Shell; $lnk=$w.CreateShortcut([Environment]::GetFolderPath('Desktop')+'\InkChange.lnk'); $lnk.TargetPath='%TARGET%'; $lnk.WorkingDirectory='%BASE%'; $lnk.IconLocation='%BASE%\app\icon.ico'; $lnk.WindowStyle=7; $lnk.Save()"
echo.
echo A "InkChange" shortcut is now on your Desktop.
pause
