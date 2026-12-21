@echo off
cd /d "%~dp0"
python run_all.py
if errorlevel 1 goto failed
start "" "index.html"
exit /b 0
:failed
echo Run failed. Check the messages above.
pause
