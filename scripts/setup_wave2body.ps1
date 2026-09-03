[CmdletBinding()]
param(
    [string]$Destination = (Join-Path $PSScriptRoot "..\third_party\Wave2Body")
)

$ErrorActionPreference = "Stop"
$Repository = "https://github.com/Galaxywalk/Wave2Body.git"
$Revision = "35469eaf8460bfc4a876012f3dcd8fdef92424ed"
$Destination = [System.IO.Path]::GetFullPath($Destination)
$Parent = Split-Path -Parent $Destination

New-Item -ItemType Directory -Force -Path $Parent | Out-Null
if (-not (Test-Path -LiteralPath (Join-Path $Destination ".git"))) {
    & git clone --no-checkout $Repository $Destination
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to clone Wave2Body"
    }
    & git -C $Destination checkout --detach $Revision
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to check out pinned Wave2Body revision $Revision"
    }
}

$ActualRevision = (& git -C $Destination rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $ActualRevision -ne $Revision) {
    throw "Wave2Body at $Destination is $ActualRevision; expected pinned revision $Revision"
}

Write-Host "Wave2Body source is pinned at $Revision"
Write-Host "Download the official checkpoint bundle separately, then pass a tokenizer checkpoint"
Write-Host "to: python -m cuhkx.sensors --wave2body-checkpoint <checkpoint>"
