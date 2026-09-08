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

    python -m uv sync --python 3.12 --extra dev --extra stage3
    if ($LASTEXITCODE -ne 0) { throw 'uv could not install the Stage 3 environment.' }

    & (Join-Path $ProjectRoot '.venv\Scripts\python.exe') -m cuhkx.stage3 check
    if ($LASTEXITCODE -ne 0) {
        throw 'Stage 3 access or environment check failed. Follow the printed instructions.'
    }

    if ($DownloadModel) {
        & (Join-Path $PSScriptRoot 'download_stage3.ps1')
        if ($LASTEXITCODE -ne 0) { throw 'The Stage 3 checkpoint download failed.' }
    }
}
finally {
    Pop-Location
}

Write-Host 'InternVideo2 Stage 3 environment is ready.'
