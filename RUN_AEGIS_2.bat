@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo AEGIS needs its local Python environment. See README.md for setup.
  exit /b 1
)
if not exist "experiments\m04b\frozen-selection.json" (
  echo The tested AEGIS 2.0 selection is missing. See README.md.
  exit /b 1
)
".venv\Scripts\python.exe" main.py --recommended-v4 --preset multiple %*
exit /b %ERRORLEVEL%
