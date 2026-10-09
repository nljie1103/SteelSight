@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo ERROR: Python virtual environment was not found.
  echo Expected: %PYTHON%
  echo Place SteelSight files into the Project 5 folder, under the Deep Learning course folder.
  pause
  exit /b 1
)
if not exist "%~dp0trained_models\steel_resnet18_best.pth" (
  echo WARNING: Trained model is missing from trained_models folder.
  echo Please copy your trained_model files into the current Project 5 directory.
)
echo Starting SteelSight on http://127.0.0.1:8501 ...
"%PYTHON%" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 (
  echo Streamlit failed to start. Check the error above.
)
pause
