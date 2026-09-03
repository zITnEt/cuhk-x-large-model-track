param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $ProjectRoot

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment was not found at $python"
}
$headFormatVersion = (& $python -c "from cuhkx.stage2_head import HEAD_FORMAT_VERSION; print(HEAD_FORMAT_VERSION)" | Select-Object -Last 1)
if ($LASTEXITCODE -ne 0 -or $headFormatVersion -notmatch '^\d+$') {
    throw "Could not read the current head checkpoint format"
}
$temporalLayers = (& $python -c "from cuhkx.stage2_head import TEMPORAL_ENCODER_LAYERS; print(TEMPORAL_ENCODER_LAYERS)" | Select-Object -Last 1)
if ($LASTEXITCODE -ne 0 -or $temporalLayers -notmatch '^\d+$') {
    throw "Could not read the current temporal encoder depth"
}
$checkpointPrefix = "stage2_heads_64w_imu_skeleton_v${headFormatVersion}_t${temporalLayers}"
$features = Join-Path $ProjectRoot "artifacts\features\stage2_train_64w_imu_skeleton.npz"
$searchCheckpoint = Join-Path $ProjectRoot "artifacts\models\${checkpointPrefix}_search50x50.pt"
$finalCheckpoint = Join-Path $ProjectRoot "artifacts\models\${checkpointPrefix}_best_retrained_200e.pt"
$trialDirectory = Join-Path $ProjectRoot "artifacts\models\${checkpointPrefix}_trials"
$testVideoFeatures = Join-Path $ProjectRoot "artifacts\features\stage2_test_64w.npz"
$testMultimodalFeatures = Join-Path $ProjectRoot "artifacts\features\stage2_test_64w_imu_skeleton.npz"

if (-not (Test-Path -LiteralPath $features)) {
    throw "Six-modality feature archive was not found at $features"
}

New-Item -ItemType Directory -Force -Path $trialDirectory | Out-Null
Write-Output "[$(Get-Date -Format o)] Starting resumable IMU+skeleton search: 50 trials x 50 epochs."
for ($trial = 1; $trial -le 50; $trial += 1) {
    $trialCheckpoint = Join-Path $trialDirectory ("trial_{0:D2}.pt" -f $trial)
    $trialIsValid = $false
    if (Test-Path -LiteralPath $trialCheckpoint) {
        & $python -c "import sys, torch; from cuhkx.stage2_head import HEAD_FORMAT_VERSION; c=torch.load(sys.argv[1], map_location='cpu', weights_only=True); assert c['format_version'] == HEAD_FORMAT_VERSION and c['search']['best_trial'] == int(sys.argv[2])" $trialCheckpoint $trial
        $trialIsValid = $LASTEXITCODE -eq 0
    }
    if ($trialIsValid) {
        Write-Output "[$(Get-Date -Format o)] Trial $trial already complete; resuming past it."
        continue
    }
    Write-Output "[$(Get-Date -Format o)] Starting trial $trial of 50."
    & $python -m cuhkx.stage2 train-head `
        --features $features `
        --output $trialCheckpoint `
        --epochs 50 `
        --search-points 50 `
        --trial $trial
    if ($LASTEXITCODE -ne 0) {
        throw "Sensor-enhanced trial $trial failed with exit code $LASTEXITCODE"
    }
}

$best = @(& $python -c "import pathlib,sys,torch; paths=pathlib.Path(sys.argv[1]).glob('trial_*.pt'); rows=[(float((c:=torch.load(p,map_location='cpu',weights_only=True))['search']['best_weighted_validation_accuracy']),int(c['search']['best_trial']),str(p)) for p in paths]; score,trial,path=max(rows); print(trial); print(path)" $trialDirectory)
if ($LASTEXITCODE -ne 0 -or $best.Count -ne 2 -or $best[0] -notmatch '^\d+$') {
    throw "Could not select the best completed sensor-enhanced trial"
}
$bestTrial = [int]$best[0]
$bestTrialCheckpoint = $best[1]
Copy-Item -LiteralPath $bestTrialCheckpoint -Destination $searchCheckpoint -Force

Write-Output "[$(Get-Date -Format o)] Search complete. Best trial: $bestTrial. Starting 200 epochs."
$finalIsValid = $false
if (Test-Path -LiteralPath $finalCheckpoint) {
    & $python -c "import sys,torch; from cuhkx.stage2_head import HEAD_FORMAT_VERSION; c=torch.load(sys.argv[1],map_location='cpu',weights_only=True); assert c['format_version']==HEAD_FORMAT_VERSION and c['epochs']==200 and c['search']['best_trial']==int(sys.argv[2])" $finalCheckpoint $bestTrial
    $finalIsValid = $LASTEXITCODE -eq 0
}
if (-not $finalIsValid) {
    & $python -m cuhkx.stage2 train-head `
        --features $features `
        --output $finalCheckpoint `
        --epochs 200 `
        --search-points 50 `
        --trial $bestTrial
    if ($LASTEXITCODE -ne 0) {
        throw "The sensor-enhanced 200-epoch retraining failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Output "[$(Get-Date -Format o)] Matching final checkpoint already exists; skipping retraining."
}

Write-Output "[$(Get-Date -Format o)] Sensor-enhanced training complete: $finalCheckpoint"

Write-Output "[$(Get-Date -Format o)] Starting 64-window InternVideo2 preprocessing for test clips."
& $python -m cuhkx.stage2 features `
    --split test `
    --windows 64 `
    --temporal-windows 64 `
    --dtype bf16 `
    --output $testVideoFeatures
if ($LASTEXITCODE -ne 0) {
    throw "The 64-window test-video preprocessing failed with exit code $LASTEXITCODE"
}

Write-Output "[$(Get-Date -Format o)] Appending test IMU and skeleton features."
& $python -m cuhkx.sensors $testVideoFeatures `
    --output $testMultimodalFeatures `
    --workers 16
if ($LASTEXITCODE -ne 0) {
    throw "The test sensor preprocessing failed with exit code $LASTEXITCODE"
}

Write-Output "[$(Get-Date -Format o)] Test preprocessing complete: $testMultimodalFeatures"
