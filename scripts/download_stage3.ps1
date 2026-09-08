[CmdletBinding()]
param(
    [string]$ModelId = 'OpenGVLab/InternVideo2-Chat-8B',
    [string]$CacheDir = 'D:\models\huggingface\hub'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$HfExecutable = Join-Path $ProjectRoot '.venv\Scripts\hf.exe'

if (-not (Test-Path -LiteralPath $HfExecutable)) {
    throw 'Hugging Face CLI is missing. Run scripts\setup_stage3.ps1 first.'
}

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
& $HfExecutable auth whoami
if ($LASTEXITCODE -ne 0) { throw 'Hugging Face login is required.' }

Write-Host "Downloading $ModelId to cache $CacheDir"
& $HfExecutable download $ModelId --cache-dir $CacheDir
if ($LASTEXITCODE -ne 0) {
    throw 'Download failed. Confirm that access was accepted for InternVideo2-Chat-8B and Mistral-7B-Instruct-v0.3.'
}

Write-Host 'Checkpoint download complete.'
