$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'

Push-Location $ProjectRoot
try {
    & $Python -m cuhkx.cli baseline
    if ($LASTEXITCODE -ne 0) { throw 'Baseline generation failed.' }
    & $Python -m cuhkx.cli validate-submission 'artifacts\submissions\baseline_semantic_prior.csv'
    if ($LASTEXITCODE -ne 0) { throw 'Baseline validation failed.' }
}
finally {
    Pop-Location
}
