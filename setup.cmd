@echo off
rem Sets up printopt's Python environment OUTSIDE OneDrive, in %LOCALAPPDATA%\printopt\venv.
rem Safe to run again: it only installs what's missing or changed.
setlocal
set "VENV=%LOCALAPPDATA%\printopt\venv"
cd /d "%~dp0"

where uv >nul 2>nul
if %errorlevel%==0 (set "UV=uv") else (set "UV=python -m uv")

if not exist "%VENV%\Scripts\python.exe" (
    %UV% venv "%VENV%" --python 3.12 || exit /b 1
)
%UV% pip install --python "%VENV%\Scripts\python.exe" -e ".[dev]" || exit /b 1

echo.
echo Done. Start the app with run.cmd
