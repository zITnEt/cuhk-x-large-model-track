$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runRoot = Join-Path $projectRoot 'artifacts/models/hierarchical_cv_20260906'
$pidPath = Join-Path $runRoot 'laptop-process.json'
if (Test-Path -LiteralPath $pidPath) {
    $previous = Get-Content -LiteralPath $pidPath -Raw | ConvertFrom-Json
    $existing = Get-Process -Id $previous.pid -ErrorAction SilentlyContinue
    if ($existing -and [Math]::Abs(($existing.StartTime - [datetime]$previous.started_at).TotalSeconds) -lt 60) {
        Write-Output "Laptop worker already running: $($existing.Id)"
        return
    }
}
$oldPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $runRoot 'runtime'
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $worker = Start-Process -FilePath "$projectRoot/.venv/Scripts/python.exe" `
        -ArgumentList @('-u','-m','cuhkx.hierarchical_cv_search','run',
        '--features','artifacts/features/stage2_train_hierarchical_aux12_v2.npz',
        '--manifest','artifacts/models/hierarchical_cv_20260906/manifest.json',
        '--output','artifacts/models/hierarchical_cv_20260906/laptop','--worker','laptop') `
        -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$runRoot/laptop.$stamp.stdout.log" `
        -RedirectStandardError "$runRoot/laptop.$stamp.stderr.log"
    @{pid=$worker.Id;started_at=(Get-Date -Format o)} | ConvertTo-Json |
        Set-Content -LiteralPath $pidPath
    Write-Output "Resumed laptop worker: $($worker.Id)"
} finally {
    $env:PYTHONPATH = $oldPythonPath
}
