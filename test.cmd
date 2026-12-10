@echo off
rem Runs the automated tests.
setlocal
set "PY=%LOCALAPPDATA%\printopt\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo The Python environment is missing. Run setup.cmd first.
    exit /b 1
)
set "PYTHONPYCACHEPREFIX=%LOCALAPPDATA%\printopt\pycache"
cd /d "%~dp0"
"%PY%" -m pytest %*
