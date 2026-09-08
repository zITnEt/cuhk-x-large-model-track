param(
    [int]$ParentProcessId,
    [int]$WorkerProcessId,
    [string]$ProgressPath
)

while ($true) {
    if (Test-Path -LiteralPath $ProgressPath) {
        try {
            $progress = Get-Content -LiteralPath $ProgressPath -Raw | ConvertFrom-Json
            if ($progress.status -eq 'training' -and [int]$progress.epoch -ge 100) {
                Stop-Process -Id $WorkerProcessId -Force -ErrorAction SilentlyContinue
                Stop-Process -Id $ParentProcessId -Force -ErrorAction SilentlyContinue
                break
            }
            if ($progress.status -eq 'complete') { break }
        } catch { }
    }
    Start-Sleep -Seconds 8
}
