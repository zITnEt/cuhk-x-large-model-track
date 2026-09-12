[CmdletBinding()]
param(
    [string]$DatasetRef = "zafarnematov/cuhkx-stage2-training-assets",
    [string]$KernelRef = "zafarnematov/cuhkx-stage2-head-training",
    [string]$VersionMessage = "Refresh CUHK-X Stage 2 training assets",
    [switch]$StageOnly
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$KaggleExe = Join-Path $ProjectRoot ".venv\Scripts\kaggle.exe"
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$FeatureFile = Join-Path $ProjectRoot "artifacts\features\stage2_train_64w_imu_skeleton.npz"
$UniVTGCheckpoint = Join-Path $ProjectRoot "artifacts\univtg-official\model_best.ckpt"
$KaggleFolder = Join-Path $ProjectRoot "kaggle"
$StageRoot = Join-Path $ProjectRoot "artifacts\kaggle-upload"
$StageRootResolved = [System.IO.Path]::GetFullPath($StageRoot)
$ArtifactRootResolved = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot "artifacts")) + [System.IO.Path]::DirectorySeparatorChar

if (-not $StageRootResolved.StartsWith($ArtifactRootResolved, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to stage outside the project artifacts directory: $StageRootResolved"
}
if (-not (Test-Path -LiteralPath $KaggleExe)) {
    throw "Kaggle CLI not found at $KaggleExe"
}
if (-not (Test-Path -LiteralPath $FeatureFile)) {
    throw "Training features not found at $FeatureFile"
}
if (-not (Test-Path -LiteralPath $UniVTGCheckpoint)) {
    throw "UniVTG checkpoint not found. Run scripts/setup_univtg.py first."
}

& $PythonExe -c "from cuhkx.limu_bert import verify_files; verify_files()"
if ($LASTEXITCODE -ne 0) { throw "Install and verify original LIMU-BERT before publishing." }
& $PythonExe -c "from cuhkx.univtg import verify_univtg_checkpoint; verify_univtg_checkpoint()"
if ($LASTEXITCODE -ne 0) { throw "Install and verify the official UniVTG checkpoint." }

New-Item -ItemType Directory -Force -Path $StageRootResolved | Out-Null
$Archive = Join-Path $StageRootResolved "cuhkx_project.tar.gz"
$FeatureLink = Join-Path $StageRootResolved "stage2_train_64w_imu_skeleton.npz"
$UniVTGLink = Join-Path $StageRootResolved "univtg_model_best.ckpt"
$DatasetMetadata = Join-Path $StageRootResolved "dataset-metadata.json"

Push-Location $ProjectRoot
try {
    tar --exclude=__pycache__ --exclude=*.pyc -czf $Archive src pyproject.toml README.md LICENSE third_party/limu_bert_original
    if ($LASTEXITCODE -ne 0) { throw "Could not build the project source archive." }
}
finally {
    Pop-Location
}

if (Test-Path -LiteralPath $FeatureLink) {
    $ResolvedLink = (Resolve-Path -LiteralPath $FeatureLink).Path
    if (-not $ResolvedLink.StartsWith($StageRootResolved, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to replace a staged file outside $StageRootResolved"
    }
    Remove-Item -LiteralPath $FeatureLink -Force
}
New-Item -ItemType HardLink -Path $FeatureLink -Target $FeatureFile | Out-Null
if (Test-Path -LiteralPath $UniVTGLink) {
    $ResolvedUniVTGLink = (Resolve-Path -LiteralPath $UniVTGLink).Path
    if (-not $ResolvedUniVTGLink.StartsWith($StageRootResolved, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to replace a staged file outside $StageRootResolved"
    }
    Remove-Item -LiteralPath $UniVTGLink -Force
}
New-Item -ItemType HardLink -Path $UniVTGLink -Target $UniVTGCheckpoint | Out-Null
Copy-Item -LiteralPath (Join-Path $KaggleFolder "dataset-metadata.json") -Destination $DatasetMetadata -Force

if ($StageOnly) {
    Write-Host "Upload-ready private Kaggle assets: $StageRootResolved"
    return
}

# Do not treat authentication/permission failures as a missing dataset, or push
# a new notebook over an active training session.
$KernelStatus = (& $KaggleExe kernels status $KernelRef 2>&1 | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw "Cannot access Kaggle notebook: $KernelStatus" }
if ($KernelStatus -match "(?i)running|queued") { throw "Notebook is active; wait before publishing: $KernelStatus" }

$oldErrPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$DatasetListing = (& $KaggleExe datasets files $DatasetRef --csv 2>&1 | Out-String).Trim()
$ErrorActionPreference = $oldErrPref
$DatasetExists = $LASTEXITCODE -eq 0
if (-not $DatasetExists -and $DatasetListing -notmatch "(?i)404|403|not found|forbidden") {
    throw "Cannot access Kaggle dataset: $DatasetListing"
}
if ($DatasetExists) {
    & $KaggleExe datasets version -p $StageRootResolved -m $VersionMessage -r skip
}
else {
    & $KaggleExe datasets create -p $StageRootResolved -r skip
}
if ($LASTEXITCODE -ne 0) { throw "Kaggle dataset upload failed." }

$Deadline = (Get-Date).AddMinutes(20)
do {
    $Status = (& $KaggleExe datasets status $DatasetRef 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { throw "Could not read Kaggle dataset status: $Status" }
    Write-Host $Status
    if ($Status -match "(?i)ready") { break }
    if ($Status -match "(?i)error|failed") { throw "Kaggle dataset processing failed: $Status" }
    if ((Get-Date) -ge $Deadline) { throw "Timed out waiting for Kaggle dataset processing." }
    Start-Sleep -Seconds 15
} while ($true)

& $KaggleExe kernels push -p $KaggleFolder --accelerator NvidiaTeslaT4
if ($LASTEXITCODE -ne 0) { throw "Kaggle notebook push failed." }

Write-Host "Private dataset: https://www.kaggle.com/datasets/$DatasetRef"
Write-Host "Private notebook: https://www.kaggle.com/code/$KernelRef"
