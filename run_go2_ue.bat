@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo [ERROR] Virtual environment not found: %PYTHON_EXE%
  echo Run: .\setup.ps1
  exit /b 1
)

if "%~1"=="" (
  "%PYTHON_EXE%" go2_demo.py --viewer --ue-stream
) else (
  "%PYTHON_EXE%" go2_demo.py --ue-stream %*
)

exit /b %ERRORLEVEL%
