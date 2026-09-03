[CmdletBinding()]
param(
    [switch]$DownloadModel
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Push-Location $ProjectRoot
try {
    python -m uv python install 3.12
    if ($LASTEXITCODE -ne 0) { throw 'uv could not install Python 3.12.' }

    python -m uv sync --python 3.12 --extra dev --extra stage2
    if ($LASTEXITCODE -ne 0) { throw 'uv could not install the Stage 2 environment.' }

    & (Join-Path $PSScriptRoot 'prepare_internvideo2.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'The InternVideo2 source setup failed.' }

    if ($DownloadModel) {
        & (Join-Path $PSScriptRoot 'download_stage2.ps1')
        if ($LASTEXITCODE -ne 0) { throw 'The Stage 2 checkpoint download failed.' }
        & (Join-Path $ProjectRoot '.venv\Scripts\python.exe') (Join-Path $PSScriptRoot 'setup_univtg.py')
        if ($LASTEXITCODE -ne 0) { throw 'The UniVTG checkpoint download failed.' }
    }

    & (Join-Path $ProjectRoot '.venv\Scripts\python.exe') -m pytest
    if ($LASTEXITCODE -ne 0) { throw 'The unit tests failed.' }
    & (Join-Path $ProjectRoot '.venv\Scripts\python.exe') -m ruff check .
    if ($LASTEXITCODE -ne 0) { throw 'The lint check failed.' }
}
finally {
    Pop-Location
}

Write-Host 'Stage 2 code and environment are ready.'
Write-Host 'Run: .\.venv\Scripts\python.exe -m cuhkx.stage2 check'
