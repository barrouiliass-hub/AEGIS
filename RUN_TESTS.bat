@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo AEGIS needs its local Python environment. See README.md for setup.
  exit /b 1
)
if not exist "output" mkdir "output"
".venv\Scripts\python.exe" -m pytest --junitxml=output\aegis-tests.xml %*
exit /b %ERRORLEVEL%
