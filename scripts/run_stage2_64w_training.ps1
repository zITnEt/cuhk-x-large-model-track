param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $ProjectRoot

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$features = Join-Path $ProjectRoot "artifacts\features\stage2_train_64w.npz"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment was not found at $python"
}

$temporalLayers = (& $python -c "from cuhkx.stage2_head import TEMPORAL_ENCODER_LAYERS; print(TEMPORAL_ENCODER_LAYERS)" | Select-Object -Last 1)
if ($LASTEXITCODE -ne 0 -or $temporalLayers -notmatch '^\d+$') {
    throw "Could not read the current temporal encoder depth"
}
$searchCheckpoint = Join-Path $ProjectRoot "artifacts\models\stage2_heads_64w_t${temporalLayers}_search50x50.pt"
$finalCheckpoint = Join-Path $ProjectRoot "artifacts\models\stage2_heads_64w_t${temporalLayers}_best_retrained_200e.pt"

Write-Output "[$(Get-Date -Format o)] Waiting for completed 64-window features: $features"
while (-not (Test-Path -LiteralPath $features)) {
    Start-Sleep -Seconds 15
}

# The archive becomes visible while NumPy is still finishing the write. Wait for
# a stable file size and then prove that the complete archive can be opened.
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

Write-Output "[$(Get-Date -Format o)] Features are complete. Starting 50 trials x 50 epochs."
& $python -m cuhkx.stage2 train-head `
    --features $features `
    --output $searchCheckpoint `
    --epochs 50 `
    --search-points 50
if ($LASTEXITCODE -ne 0) {
    throw "The 50-trial search failed with exit code $LASTEXITCODE"
}

$bestTrial = (& $python -c "import sys, torch; checkpoint=torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(checkpoint['search']['best_trial'])" $searchCheckpoint | Select-Object -Last 1)
if ($LASTEXITCODE -ne 0 -or $bestTrial -notmatch '^\d+$') {
    throw "Could not read the best trial from $searchCheckpoint"
}

Write-Output "[$(Get-Date -Format o)] Search complete. Best trial: $bestTrial. Starting its 200-epoch retraining run."
& $python -m cuhkx.stage2 train-head `
    --features $features `
    --output $finalCheckpoint `
    --epochs 200 `
    --search-points 50 `
    --trial ([int]$bestTrial)
if ($LASTEXITCODE -ne 0) {
    throw "The 200-epoch retraining run failed with exit code $LASTEXITCODE"
}

Write-Output "[$(Get-Date -Format o)] Training pipeline complete: $finalCheckpoint"
