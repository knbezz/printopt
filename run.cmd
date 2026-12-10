@echo off
rem Starts printopt. Any extra arguments go to the app, e.g.  run.cmd samples\bracket.step
setlocal
set "PY=%LOCALAPPDATA%\printopt\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo The Python environment is missing. Run setup.cmd first.
    exit /b 1
)
rem Keep Python's cache files out of OneDrive.
set "PYTHONPYCACHEPREFIX=%LOCALAPPDATA%\printopt\pycache"
"%PY%" -m printopt %*
