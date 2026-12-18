@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo AEGIS needs its local Python environment. See README.md for setup.
  exit /b 1
)
if not exist "models\m03\deployment.json" (
  echo Final checkpoints are missing. Use the submission archive or see README.md for training.
  exit /b 1
)
".venv\Scripts\python.exe" main.py --mode predictive_v3 --preset multiple %*
exit /b %ERRORLEVEL%
