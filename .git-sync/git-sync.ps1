param(
    [ValidateSet("Full", "Push")]
    [string]$Mode = "Full"
)

$ErrorActionPreference = "Stop"

$gitSyncCandidateRoot = Split-Path -Parent $PSScriptRoot
$gitSyncRepoRoot = (& git -C $gitSyncCandidateRoot rev-parse --show-toplevel 2>$null).Trim()
if (-not $gitSyncRepoRoot) {
    exit 1
}

$gitSyncCommonDir = (& git -C $gitSyncRepoRoot rev-parse --git-common-dir 2>$null).Trim()
if (-not [System.IO.Path]::IsPathRooted($gitSyncCommonDir)) {
    $gitSyncCommonDir = [System.IO.Path]::GetFullPath((Join-Path $gitSyncRepoRoot $gitSyncCommonDir))
}

$gitSyncLogPath = Join-Path $gitSyncCommonDir "auto-sync.log"
$gitSyncLockPath = Join-Path $gitSyncCommonDir "auto-sync.lock"
$gitSyncLock = $null

function Write-GitSyncLog {
    param([string]$Message)

    $gitSyncTimestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -LiteralPath $gitSyncLogPath -Value "[$gitSyncTimestamp] $Message"
}

function Invoke-GitSyncCommand {
    param([string[]]$Arguments)

    $gitSyncPreviousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $gitSyncOutput = @(& git -C $gitSyncRepoRoot @Arguments 2>&1)
        $gitSyncExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $gitSyncPreviousPreference
    }
    foreach ($gitSyncLine in $gitSyncOutput) {
        Write-GitSyncLog $gitSyncLine.ToString()
    }
    return $gitSyncExitCode
}

try {
    try {
        $gitSyncLock = [System.IO.File]::Open(
            $gitSyncLockPath,
            [System.IO.FileMode]::OpenOrCreate,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None
        )
    }
    catch [System.IO.IOException] {
        exit 0
    }

    Write-GitSyncLog "Starting $Mode sync."

    & git -C $gitSyncRepoRoot remote get-url origin *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-GitSyncLog "Skipped: remote 'origin' is not configured."
        exit 1
    }

    if ($Mode -eq "Full") {
        if ((Invoke-GitSyncCommand @("fetch", "--prune", "--tags", "origin")) -ne 0) {
            Write-GitSyncLog "Fetch failed; no local branch was changed."
            exit 1
        }

        $gitSyncCheckedOut = @{}
        $gitSyncWorktreePath = $null
        foreach ($gitSyncWorktreeLine in @(& git -C $gitSyncRepoRoot worktree list --porcelain)) {
            if ($gitSyncWorktreeLine.StartsWith("worktree ")) {
                $gitSyncWorktreePath = $gitSyncWorktreeLine.Substring(9)
            }
            elseif ($gitSyncWorktreeLine.StartsWith("branch refs/heads/") -and $gitSyncWorktreePath) {
                $gitSyncBranchName = $gitSyncWorktreeLine.Substring(18)
                $gitSyncCheckedOut[$gitSyncBranchName] = $gitSyncWorktreePath
            }
        }

        $gitSyncBranches = @(& git -C $gitSyncRepoRoot for-each-ref "--format=%(refname:short)" refs/heads)
        foreach ($gitSyncBranch in $gitSyncBranches) {
            $gitSyncRemoteRef = "refs/remotes/origin/$gitSyncBranch"
            & git -C $gitSyncRepoRoot show-ref --verify --quiet $gitSyncRemoteRef
            if ($LASTEXITCODE -ne 0) {
                continue
            }

            $gitSyncLocalSha = (& git -C $gitSyncRepoRoot rev-parse "refs/heads/$gitSyncBranch").Trim()
            $gitSyncRemoteSha = (& git -C $gitSyncRepoRoot rev-parse $gitSyncRemoteRef).Trim()
            if ($gitSyncLocalSha -eq $gitSyncRemoteSha) {
                continue
            }

            & git -C $gitSyncRepoRoot merge-base --is-ancestor $gitSyncLocalSha $gitSyncRemoteSha
            if ($LASTEXITCODE -eq 0) {
                if ($gitSyncCheckedOut.ContainsKey($gitSyncBranch)) {
                    $gitSyncBranchWorktree = $gitSyncCheckedOut[$gitSyncBranch]
                    $gitSyncDirty = @(& git -C $gitSyncBranchWorktree status --porcelain)
                    if ($LASTEXITCODE -ne 0 -or $gitSyncDirty.Count -gt 0) {
                        Write-GitSyncLog "Skipped remote update for dirty checked-out branch '$gitSyncBranch'."
                        continue
                    }

                    if ((Invoke-GitSyncCommand @("-C", $gitSyncBranchWorktree, "merge", "--ff-only", "origin/$gitSyncBranch")) -eq 0) {
                        Write-GitSyncLog "Fast-forwarded checked-out branch '$gitSyncBranch'."
                    }
                }
                else {
                    if ((Invoke-GitSyncCommand @("update-ref", "refs/heads/$gitSyncBranch", $gitSyncRemoteSha, $gitSyncLocalSha)) -eq 0) {
                        Write-GitSyncLog "Fast-forwarded branch '$gitSyncBranch'."
                    }
                }
                continue
            }

            & git -C $gitSyncRepoRoot merge-base --is-ancestor $gitSyncRemoteSha $gitSyncLocalSha
            if ($LASTEXITCODE -ne 0) {
                Write-GitSyncLog "Skipped diverged branch '$gitSyncBranch'; manual resolution is required."
            }
        }
    }

    $gitSyncStatus = 0
    if ((Invoke-GitSyncCommand @("push", "--all", "origin")) -ne 0) {
        $gitSyncStatus = 1
    }
    else {
        $gitSyncBranches = @(& git -C $gitSyncRepoRoot for-each-ref "--format=%(refname:short)" refs/heads)
        foreach ($gitSyncBranch in $gitSyncBranches) {
            $gitSyncUpstream = (& git -C $gitSyncRepoRoot for-each-ref "--format=%(upstream:short)" "refs/heads/$gitSyncBranch").Trim()
            if (-not $gitSyncUpstream) {
                & git -C $gitSyncRepoRoot config "branch.$gitSyncBranch.remote" origin
                & git -C $gitSyncRepoRoot config "branch.$gitSyncBranch.merge" "refs/heads/$gitSyncBranch"
                Write-GitSyncLog "Configured upstream origin/$gitSyncBranch."
            }
        }
    }
    if ((Invoke-GitSyncCommand @("push", "--tags", "origin")) -ne 0) {
        $gitSyncStatus = 1
    }

    if ($gitSyncStatus -eq 0) {
        Write-GitSyncLog "Sync completed."
    }
    else {
        Write-GitSyncLog "Sync completed with push errors; see messages above."
    }
    exit $gitSyncStatus
}
catch {
    Write-GitSyncLog "Unexpected error: $($_.Exception.Message)"
    exit 1
}
finally {
    if ($gitSyncLock) {
        $gitSyncLock.Dispose()
    }
}
