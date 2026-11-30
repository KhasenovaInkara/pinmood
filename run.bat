@echo off
cd /d "%~dp0"
title PinMood

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating virtual environment .venv ...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo Python not found. Install Python 3.10-3.12 from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

if not exist ".venv\.installed" (
  echo [2/3] Installing requirements - first run takes 3-10 min, torch is big ...
  ".venv\Scripts\python" -m pip install --upgrade pip
  ".venv\Scripts\python" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Full install failed - installing lite version without torch ...
    ".venv\Scripts\python" -m pip install -r requirements-lite.txt
    if errorlevel 1 ( pause & exit /b 1 )
  )
  echo ok> ".venv\.installed"
)

echo [3/3] Starting server: http://127.0.0.1:8000   (Ctrl+C to stop)
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000"
".venv\Scripts\python" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
pause
