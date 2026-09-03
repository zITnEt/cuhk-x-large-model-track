[CmdletBinding()]
param([switch]$Finalize, [switch]$Extension, [switch]$StoppedSearch)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$RunRoot = Join-Path $ProjectRoot "artifacts\models\limu9_search"
$RunRelative = "artifacts/models/limu9_search"
if ($Extension) {
    $RunRoot = Join-Path $RunRoot "extension"
    $RunRelative += "/extension"
}
if ($StoppedSearch -and (-not $Finalize -or -not $Extension)) {
    throw "StoppedSearch is only valid with Extension and Finalize."
}
if (-not $Finalize -and (Test-Path -LiteralPath (Join-Path $RunRoot "search_stop.json"))) {
    throw "The user stopped this hyperparameter search; do not restart it."
}
$Phase = if ($Finalize) { "finalization" } else { "laptop" }
$PidFile = Join-Path $RunRoot "$Phase-process.json"
if (Test-Path -LiteralPath $PidFile) {
    $Previous = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
    $Process = Get-Process -Id $Previous.pid -ErrorAction SilentlyContinue
    if ($Process) {
        Write-Output "The $Phase process is already running with PID $($Previous.pid)."
        return
    }
}
if ($Finalize) {
    $Arguments = @("-u", "scripts/complete_limu_search.py", "--submit")
    if ($Extension) {
        $Arguments += @("--run-root", $RunRelative,
            "--parent-run", "artifacts/models/limu9_search")
    }
    if ($StoppedSearch) { $Arguments += "--stopped-search" }
} else {
    $Arguments = @("-u", "-m", "cuhkx.limu_search", "run",
        "--features", "artifacts/features/stage2_train_64w_limu9_skeleton.npz",
        "--manifest", "$RunRelative/limu9_experiment.json",
        "--output", "$RunRelative/laptop", "--worker", "laptop")
}
$LogPrefix = if ($Extension) { "limu9-extension" } else { "limu9" }
$Stdout = Join-Path $ProjectRoot "artifacts\logs\$LogPrefix-$Phase.stdout.log"
$Stderr = Join-Path $ProjectRoot "artifacts\logs\$LogPrefix-$Phase.stderr.log"
$Started = Start-Process -FilePath $PythonExe -ArgumentList $Arguments `
    -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
@{ pid = $Started.Id; phase = $Phase; started_at = (Get-Date -Format o);
   stdout = $Stdout; stderr = $Stderr } | ConvertTo-Json |
    Set-Content -LiteralPath $PidFile -Encoding utf8
Write-Output "Started $Phase with PID $($Started.Id). Logs: $Stdout"
