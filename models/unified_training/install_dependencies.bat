@echo off
setlocal
chcp 65001 >nul
set "PYTHON_EXE=%~dp0..\.venv-mujoco\Scripts\python.exe"
"%PYTHON_EXE%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
  echo [ERROR] Install failed. Check Python environment and network.
) else (
  echo Training dependencies installed.
)
pause
endlocal
