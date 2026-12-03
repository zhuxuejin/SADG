param([string]$Python = "python")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
& $Python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Cannot create Python environment. Supply a Python 3.10-3.12 executable with -Python." }
$TaskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $TaskPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
& $TaskPython -m pip install -e '.[test,xgb]'
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
Write-Output 'CPU environment ready. Run .\run_smoke.ps1'
