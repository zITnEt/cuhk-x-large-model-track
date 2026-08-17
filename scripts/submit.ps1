[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$File,
    [string]$Message = 'CUHK-X local submission'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$Kaggle = Join-Path $ProjectRoot '.venv\Scripts\kaggle.exe'
$ResolvedFile = (Resolve-Path -LiteralPath $File).Path

Push-Location $ProjectRoot
try {
    & $Python -m cuhkx.cli validate-submission $ResolvedFile
    if ($LASTEXITCODE -ne 0) { throw 'Submission validation failed; nothing was uploaded.' }
    & $Kaggle competitions submit `
        -c cuhk-x-competition-large-model-track `
        -f $ResolvedFile `
        -m $Message
    if ($LASTEXITCODE -ne 0) { throw 'Kaggle submission failed.' }
}
finally {
    Pop-Location
}

