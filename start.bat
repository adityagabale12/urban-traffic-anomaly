@echo off
rem Double-click this file on Windows. The first run installs what is needed (2 to 5 minutes).
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version >nul 2>nul || (echo Python is not installed. Get it from https://www.python.org/downloads and tick "Add python.exe to PATH". & pause & exit /b 1)
if not exist .venv\Scripts\python.exe (
  echo Setting up for the first time...
  %PY% -m venv .venv || (echo Could not create the environment. & pause & exit /b 1)
)
.venv\Scripts\python.exe -c "import fastapi, onnxruntime, cv2, scipy, multipart" >nul 2>nul || (
  .venv\Scripts\python.exe -m pip install --upgrade pip -q
  .venv\Scripts\python.exe -m pip install -r requirements.txt || (echo Install failed. Check your internet connection and run this again. & pause & exit /b 1)
)
.venv\Scripts\python.exe run.py
pause
