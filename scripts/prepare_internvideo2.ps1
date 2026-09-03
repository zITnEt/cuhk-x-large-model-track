[CmdletBinding()]
param(
    [string]$Revision = '3965eef16e2dadd0ea6c8d0cc29c8a3039df52e3'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$TargetRoot = Join-Path $ProjectRoot 'third_party\InternVideo'
$PatchPath = Join-Path $PSScriptRoot 'patches\internvideo2-stage2-windows.patch'

if (-not (Test-Path -LiteralPath (Join-Path $TargetRoot '.git'))) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $TargetRoot) | Out-Null
    git clone --filter=blob:none --no-checkout https://github.com/OpenGVLab/InternVideo.git $TargetRoot
    if ($LASTEXITCODE -ne 0) { throw 'Could not clone the official InternVideo repository.' }
    git -C $TargetRoot sparse-checkout init --cone
    if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the InternVideo sparse checkout.' }
    git -C $TargetRoot sparse-checkout set InternVideo2/multi_modality
    if ($LASTEXITCODE -ne 0) { throw 'Could not select the InternVideo2 Stage 2 source.' }
}

$ResolvedTarget = (Resolve-Path -LiteralPath $TargetRoot).Path
if (-not $ResolvedTarget.StartsWith((Resolve-Path -LiteralPath $ProjectRoot).Path)) {
    throw "Refusing to update an InternVideo checkout outside the project: $ResolvedTarget"
}

git -C $TargetRoot checkout --detach $Revision
if ($LASTEXITCODE -ne 0) { throw "Could not check out pinned InternVideo revision $Revision." }

git -C $TargetRoot apply --reverse --check $PatchPath 2>$null
if ($LASTEXITCODE -ne 0) {
    git -C $TargetRoot apply --check $PatchPath
    if ($LASTEXITCODE -ne 0) { throw 'The InternVideo Windows compatibility patch no longer applies.' }
    git -C $TargetRoot apply $PatchPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not apply the InternVideo compatibility patch.' }
}

Write-Host "InternVideo2 source is pinned at $Revision and patched for Stage 2 inference."
