$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$TaskPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $TaskPython)) { throw 'Run setup_cpu.ps1 with a Python 3.10-3.12 executable first.' }
$TaskOutput = Join-Path $PSScriptRoot ('runs\synthetic_smoke_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
& $TaskPython -X utf8 -m sadg smoke $TaskOutput
if ($LASTEXITCODE -ne 0) { throw 'Smoke verification failed; inspect the error above.' }
Write-Output ('Synthetic verification files: ' + $TaskOutput)
