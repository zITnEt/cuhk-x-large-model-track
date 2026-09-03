[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Create the project's Stage 2 environment before installing LIMU-BERT."
}

Push-Location $ProjectRoot
try {
    # Keep existing CUDA-enabled Torch; do not install upstream's 2021 pins.
    & $PythonExe -c "import torch; print('Using existing PyTorch:', torch.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "Install the Stage 2 PyTorch environment first." }
    python -m uv pip install --python $PythonExe "scipy>=1.14,<2" "numpy>=1.26,<2"
    if ($LASTEXITCODE -ne 0) { throw "Could not install LIMU-BERT's inference dependencies." }
    & $PythonExe (Join-Path $PSScriptRoot "setup_limu_bert.py")
    if ($LASTEXITCODE -ne 0) { throw "Could not install the original encoder code and weights." }
    & $PythonExe -m cuhkx.limu_bert --output artifacts/model_probe/limu_bert_local.json
    if ($LASTEXITCODE -ne 0) { throw "LIMU-BERT checkpoint verification failed." }
}
finally {
    Pop-Location
}
