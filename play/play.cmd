@echo off
cd /d "%~dp0"
"..\engine-guillotine\.venv\Scripts\python.exe" play.py %*
pause
