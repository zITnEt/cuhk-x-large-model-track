[CmdletBinding()]
param(
    [string]$DataRoot = 'D:\datasets\cuhk-x-large-model-track'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot

if (-not (Test-Path -LiteralPath 'D:\')) {
    $DataRoot = Join-Path $env:LOCALAPPDATA 'cuhk-x-large-model-track\data'
}

New-Item -ItemType Directory -Force -Path $DataRoot | Out-Null
$DataLink = Join-Path $ProjectRoot 'data'
if (-not (Test-Path -LiteralPath $DataLink)) {
    New-Item -ItemType Junction -Path $DataLink -Target $DataRoot | Out-Null
}

$EnvPath = Join-Path $ProjectRoot '.env'
if (-not (Test-Path -LiteralPath $EnvPath)) {
    "CUHKX_DATA_DIR=$DataRoot`r`nHF_TOKEN=`r`n" | Set-Content -Encoding utf8 $EnvPath
}

Push-Location $ProjectRoot
try {
    python -m uv python install 3.12
    if ($LASTEXITCODE -ne 0) { throw 'uv could not install Python 3.12.' }
    python -m uv sync --python 3.12 --extra dev --extra stage2
    if ($LASTEXITCODE -ne 0) { throw 'uv could not synchronize the environment.' }
    & (Join-Path $PSScriptRoot 'prepare_internvideo2.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'The InternVideo2 Stage 2 source setup failed.' }
    & (Join-Path $ProjectRoot '.venv\Scripts\python.exe') -m pytest
    if ($LASTEXITCODE -ne 0) { throw 'The unit tests failed.' }
    & (Join-Path $ProjectRoot '.venv\Scripts\python.exe') -m ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'The lint check failed.' }
}
finally {
    Pop-Location
}

Write-Host "Ready. Activate with: .\.venv\Scripts\Activate.ps1"
