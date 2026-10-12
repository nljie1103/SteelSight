@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON=C:\Dev\python\python314\python.exe"
if not exist "%PYTHON%" (
  echo [ERROR] Cannot find global Python: %PYTHON%
  pause
  exit /b 1
)
if not exist "%~dp0..\trained_models\steel_resnet18_best.pth" if not exist "%~dp0..\trained_models\steel_cnn_best.pth" if not exist "%~dp0..\trained_models\steel_vgg19_best.pth" (
  echo [ERROR] No trained model found in Project5\trained_models
  pause
  exit /b 1
)
"%PYTHON%" -c "import streamlit,plotly,reportlab,pandas,torch,torchvision,sklearn" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] One or more Python dependencies are missing.
  echo In PowerShell, run:
  echo ^& "C:\Dev\python\python314\python.exe" -m pip install -r ".\web\requirements.txt"
  echo from your Project 5 root folder, then restart this file.
  pause
  exit /b 1
)
echo ==============================================
echo SteelSight 3.0 - Project5 Three Model Studio
echo URL: http://127.0.0.1:8501
echo Press Ctrl+C to stop the server.
echo ==============================================
"%PYTHON%" -m streamlit run "%~dp0app.py" --server.address=127.0.0.1 --server.port=8501
if errorlevel 1 echo [ERROR] Streamlit exited with a failure.
pause
