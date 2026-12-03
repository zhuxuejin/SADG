param([string]$Python = "python")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# This wheel targets 64-bit Windows and CPython 3.12.
& $Python -c 'import platform, sys; assert sys.version_info[:2] == (3, 12) and platform.system() == "Windows" and platform.machine().lower() in ("amd64", "x86_64"), "Supply a Windows 64-bit Python 3.12 executable with -Python."'
if ($LASTEXITCODE -ne 0) { throw "Unsupported Python runtime" }
& $Python -m venv .venv-gpu
if ($LASTEXITCODE -ne 0) { throw "Cannot create the independent GPU environment" }
$TaskPython = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
$TaskWheelHash = 'fbde8f6a9ec8c76979a0d14df21c10b9e5cab6f0d106a73ca73e2179bc597cae'
$TaskWheelUrl = "https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl#sha256=$TaskWheelHash"
$TaskCachedWheel = Join-Path $PSScriptRoot '.cache\wheels\torch-2.10.0+cu128-cp312-cp312-win_amd64.whl'
if (Test-Path -LiteralPath $TaskCachedWheel -PathType Leaf) {
    if ((Get-FileHash -LiteralPath $TaskCachedWheel -Algorithm SHA256).Hash.ToLowerInvariant() -ne $TaskWheelHash) {
        throw "Cached CUDA wheel does not match the official PyTorch SHA256"
    }
    & $TaskPython -m pip install --no-deps $TaskCachedWheel
} else {
    # pip verifies the hash fragment before installing the official wheel.
    & $TaskPython -m pip install --no-deps "torch @ $TaskWheelUrl"
}
if ($LASTEXITCODE -ne 0) { throw "Official CUDA PyTorch installation failed" }
& $TaskPython -m pip install -r requirements-verified-gpu.txt -e '.[test,xgb,apk-smoke]'
if ($LASTEXITCODE -ne 0) { throw "GPU environment dependency installation failed" }
& $TaskPython -m pip check
if ($LASTEXITCODE -ne 0) { throw "Installed dependency versions are inconsistent" }
@'
import torch
assert torch.__version__ == "2.10.0+cu128", torch.__version__
assert torch.cuda.is_available(), "CUDA is unavailable; inspect the installed NVIDIA driver and hardware. This script does not modify drivers or security settings."
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
x = torch.randn(16, 16, device="cuda", requires_grad=True)
loss = (x @ x).square().mean()
loss.backward()
torch.cuda.synchronize()
assert torch.isfinite(x.grad).all()
print("CUDA runtime verified:", torch.__version__, torch.cuda.get_device_name(0))
'@ | & $TaskPython -X utf8 -
if ($LASTEXITCODE -ne 0) { throw "CUDA calculation check failed" }
Write-Output 'GPU environment ready at .venv-gpu\Scripts\python.exe. The existing CPU environment is unchanged.'
