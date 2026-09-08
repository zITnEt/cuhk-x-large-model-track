param(
    [string]$OutputRoot = 'D:\cuhkx-experiments\joint_set_motionbert_vrex'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$dataProject = Split-Path -Parent (Split-Path -Parent $projectRoot)
$pythonExe = Join-Path $dataProject '.venv\Scripts\python.exe'
$runner = Join-Path $PSScriptRoot 'run_motionbert_vrex.py'
$existing = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -like '*python*' -and $_.CommandLine -like '*run_motionbert_vrex.py*' -and
    $_.CommandLine -match '\brun\b'
}
if ($existing) {
    Write-Output "An experiment worker already exists: $($existing.ProcessId -join ', ')"
    exit 0
}
Push-Location $projectRoot
try {
    & $pythonExe $runner preflight --output $OutputRoot
    if ($LASTEXITCODE -ne 0) { throw 'Preflight did not pass; no training process started.' }
    git branch --show-current
    git status --short
    git log -5 --oneline
    git rev-parse HEAD
    $logRoot = Join-Path $OutputRoot 'logs'
    New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $arguments = @('-u', "`"$runner`"", 'run', '--output', "`"$OutputRoot`"")
    $worker = Start-Process -FilePath $pythonExe -ArgumentList $arguments `
        -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logRoot "$stamp.stdout.log") `
        -RedirectStandardError (Join-Path $logRoot "$stamp.stderr.log")
    @{ pid = $worker.Id; started_at = (Get-Date).ToUniversalTime().ToString('o');
       command = "$pythonExe $($arguments -join ' ')"; log_prefix = $stamp } |
        ConvertTo-Json | Set-Content (Join-Path $OutputRoot 'launcher.json')
    Write-Output "Started MotionBERT + V-REx worker PID $($worker.Id)"
} finally {
    Pop-Location
}
