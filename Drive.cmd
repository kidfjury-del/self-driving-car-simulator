@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u launch_local.py %*
pause
