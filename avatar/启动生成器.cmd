@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "..\work\venv\Scripts\python.exe" (
    "..\work\venv\Scripts\python.exe" -X utf8 main.py
) else (
    python -X utf8 main.py
)
pause
