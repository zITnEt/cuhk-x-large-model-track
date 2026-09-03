param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $ProjectRoot

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$features = Join-Path $ProjectRoot "artifacts\features\stage2_test_64w.npz"
$head = Join-Path $ProjectRoot "artifacts\models\stage2_heads_64w_trial8_retrained_200e.pt"
$submission = Join-Path $ProjectRoot "artifacts\submissions\stage2_trial8_64w_200e.csv"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment was not found at $python"
}
if (-not (Test-Path -LiteralPath $head)) {
    throw "Trained checkpoint was not found at $head"
}

Write-Output "[$(Get-Date -Format o)] Waiting for completed 64-window test features: $features"
while (-not (Test-Path -LiteralPath $features)) {
    Start-Sleep -Seconds 15
}

$previousLength = -1L
$stableChecks = 0
while ($stableChecks -lt 2) {
    Start-Sleep -Seconds 15
    $currentLength = (Get-Item -LiteralPath $features).Length
    if ($currentLength -eq $previousLength -and $currentLength -gt 0) {
        $stableChecks += 1
    }
    else {
        $stableChecks = 0
    }
    $previousLength = $currentLength
}

do {
    & $python -c "import sys, numpy as np; archive=np.load(sys.argv[1], allow_pickle=True); archive.files; archive.close()" $features
    $archiveReady = $LASTEXITCODE -eq 0
    if (-not $archiveReady) {
        Start-Sleep -Seconds 15
    }
} until ($archiveReady)

Write-Output "[$(Get-Date -Format o)] Test features complete. Generating submission."
& $python -m cuhkx.stage2 predict `
    --features $features `
    --head $head `
    --output $submission
if ($LASTEXITCODE -ne 0) {
    throw "Submission generation failed with exit code $LASTEXITCODE"
}

& $python -m cuhkx.cli validate-submission $submission
if ($LASTEXITCODE -ne 0) {
    throw "Submission validation failed with exit code $LASTEXITCODE"
}

Write-Output "[$(Get-Date -Format o)] Uploading submission to Kaggle."
& (Join-Path $ProjectRoot "scripts\submit.ps1") `
    -File $submission `
    -Message "64-window Trial 8, 200 epochs, Drop-DTW + L_clust, local val 60.07%"
if ($LASTEXITCODE -ne 0) {
    throw "Kaggle upload failed with exit code $LASTEXITCODE"
}

Write-Output "[$(Get-Date -Format o)] Kaggle submission uploaded successfully: $submission"
