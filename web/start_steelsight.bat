@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON=C:\Dev\python\python314\python.exe"
if not exist "%PYTHON%" (
  echo ERROR: Global Python was not found at:
  echo %PYTHON%
  pause
  exit /b 1
)
if not exist "%~dp0..\trained_models\steel_resnet18_best.pth" (
  echo ERROR: Trained model is missing:
  echo %~dp0..\trained_models\steel_resnet18_best.pth
  echo Keep trained_models in the Project 5 ROOT directory, next to web.
  pause
  exit /b 1
)
if not exist "%~dp0..\trained_models\steel_resnet18_config.json" (
  echo ERROR: Model configuration is missing:
  echo %~dp0..\trained_models\steel_resnet18_config.json
  pause
  exit /b 1
)
"%PYTHON%" -c "import torch, torchvision, streamlit, pandas, PIL" >nul 2>&1
if errorlevel 1 (
  echo ERROR: Python packages are missing in the GLOBAL environment.
  echo Run: "%PYTHON%" -m pip install streamlit pandas pillow torch torchvision
  pause
  exit /b 1
)
echo Starting SteelSight at http://127.0.0.1:8501 ...
"%PYTHON%" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 echo ERROR: Streamlit failed, review the messages above.
pause
