[CmdletBinding()]
param([switch]$Finalize)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RunRelative = "artifacts/models/ctc_calibration_search_20260901"
$RunRoot = Join-Path $ProjectRoot $RunRelative
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$SourceRoot = Join-Path $RunRoot "runtime\project\src"
if (-not (Test-Path -LiteralPath (Join-Path $SourceRoot "cuhkx\limu_search.py"))) {
    throw "Prepare and verify the immutable training source bundle first."
}
$Phase = if ($Finalize) { "finalization" } else { "laptop" }
$PidFile = Join-Path $RunRoot "$Phase-process.json"
if (Test-Path -LiteralPath $PidFile) {
    $Previous = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
    $Existing = Get-Process -Id $Previous.pid -ErrorAction SilentlyContinue
    $SameStart = $Existing -and (
        [Math]::Abs(($Existing.StartTime - [DateTime]$Previous.started_at).TotalSeconds) -lt 60
    )
    if ($SameStart) {
        Write-Output "$Phase is already running with PID $($Previous.pid)."
        return
    }
}
if ($Finalize) {
    $Arguments = @("-u", "scripts/complete_limu_search.py", "--submit",
        "--run-root", $RunRelative)
} else {
    $Arguments = @("-u", "-m", "cuhkx.limu_search", "run",
        "--features", "artifacts/features/stage2_train_64w_limu9_skeleton.npz",
        "--manifest", "$RunRelative/limu9_experiment.json",
        "--output", "$RunRelative/laptop", "--worker", "laptop")
}
$Stdout = Join-Path $RunRoot "$Phase.stdout.log"
$Stderr = Join-Path $RunRoot "$Phase.stderr.log"
$OldPythonPath = $env:PYTHONPATH
$OldDataDir = $env:CUHKX_DATA_DIR
try {
    $env:PYTHONPATH = $SourceRoot
    $env:CUHKX_DATA_DIR = Join-Path $ProjectRoot "data"
    $Started = Start-Process -FilePath $PythonExe -ArgumentList $Arguments `
        -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
} finally {
    $env:PYTHONPATH = $OldPythonPath
    $env:CUHKX_DATA_DIR = $OldDataDir
}
@{ pid = $Started.Id; phase = $Phase; started_at = (Get-Date -Format o);
   stdout = $Stdout; stderr = $Stderr; source = $SourceRoot } | ConvertTo-Json |
    Set-Content -LiteralPath $PidFile -Encoding utf8
Write-Output "Started $Phase with PID $($Started.Id). Logs: $Stdout"
