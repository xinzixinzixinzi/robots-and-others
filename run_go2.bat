@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo [ERROR] Virtual environment not found: %PYTHON_EXE%
  echo Run: python -m venv .venv
  exit /b 1
)

"%PYTHON_EXE%" -c "import mujoco" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] MuJoCo is not installed in .venv.
  echo Run: .\setup.ps1
  exit /b 1
)

if "%~1"=="" (
  "%PYTHON_EXE%" go2_demo.py --viewer
) else (
  "%PYTHON_EXE%" go2_demo.py %*
)

exit /b %ERRORLEVEL%
