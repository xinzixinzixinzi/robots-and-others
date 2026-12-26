[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $projectDir '.venv\Scripts\python.exe'

Set-Location -LiteralPath $projectDir

if (-not (Test-Path -LiteralPath $venvPython)) {
    python -m venv .venv
}

& $venvPython -m pip install --upgrade -r requirements.txt
& $venvPython demo.py --duration 1 --headless

Write-Host 'Setup complete. Run .\run_demo.bat to open the viewer.'

