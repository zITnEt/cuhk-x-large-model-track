[CmdletBinding()]
param(
    [string]$ModelId = 'OpenGVLab/InternVideo2-Stage2_1B-224p-f4',
    [string]$CacheDir = 'D:\models\huggingface\hub'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$HfExecutable = Join-Path $ProjectRoot '.venv\Scripts\hf.exe'

if (-not (Test-Path -LiteralPath $HfExecutable)) {
    throw 'Hugging Face CLI is missing. Run scripts\setup_stage2.ps1 first.'
}

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
& $HfExecutable auth whoami
if ($LASTEXITCODE -ne 0) { throw 'Hugging Face login is required.' }

Write-Host "Downloading the 1B Stage 2 checkpoint to $CacheDir"
& $HfExecutable download $ModelId 'InternVideo2-stage2_1b-224p-f4.pt' --cache-dir $CacheDir
if ($LASTEXITCODE -ne 0) {
    throw "Download failed. Request access at https://huggingface.co/$ModelId and rerun this script."
}

Write-Host 'Downloading the BERT tokenizer used by Stage 2'
& $HfExecutable download google-bert/bert-large-uncased `
    config.json tokenizer_config.json vocab.txt --cache-dir $CacheDir
if ($LASTEXITCODE -ne 0) { throw 'Could not download the BERT tokenizer files.' }

Write-Host 'InternVideo2 Stage 2 weights and tokenizer are cached.'
