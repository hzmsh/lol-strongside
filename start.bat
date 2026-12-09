@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
title lol-strongside
cd /d "%~dp0"

echo [lol-strongside] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.10+ and check "Add Python to PATH".
    pause
    exit /b 1
)

python -c "import fastapi, uvicorn, httpx, dotenv" >nul 2>&1
if errorlevel 1 (
    echo [lol-strongside] First run: installing dependencies...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

echo [lol-strongside] Starting server at http://127.0.0.1:8765 ...
python main.py %*
pause
