[CmdletBinding()]
param(
    [ValidateSet('GoogleDrive', 'HuggingFace')]
    [string]$Source = 'GoogleDrive',
    [switch]$SkipMedia,
    [switch]$SkipExtract
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    throw 'Run scripts\setup.ps1 first.'
}

$DataItem = Get-Item -LiteralPath (Join-Path $ProjectRoot 'data')
$DataRoot = $DataItem.Target
if ($DataRoot -is [array]) { $DataRoot = $DataRoot[0] }
$SourceRoot = Join-Path $DataRoot ("source\" + $Source.ToLowerInvariant())
$RawTraining = Join-Path $DataRoot 'raw\Training'
$RawTesting = Join-Path $DataRoot 'raw\Testing'
$MediaRoot = Join-Path $DataRoot 'media'
$SensorRoot = Join-Path $DataRoot 'sensors'
New-Item -ItemType Directory -Force -Path $SourceRoot,$RawTraining,$RawTesting,$MediaRoot,$SensorRoot | Out-Null

if ($Source -eq 'GoogleDrive') {
    # Per-file downloads prevent a quota-limited archive from blocking the small CSVs.
    $Files = @(
        @{ Id = '1Dn1tc9GUV8YcQ4nJ8HNAJD436dm8J6p2'; Relative = 'Training\training_qa.csv'; Media = $false },
        @{ Id = '1FHjw27aTtNR5-Lsx7H1CECGONmhrEHO0'; Relative = 'Testing\test_qa.csv'; Media = $false },
        @{ Id = '1_KxqfLSl37Fs9BT0aSxT-N7c6LIDlS62'; Relative = 'Testing\sample_submission.csv'; Media = $false },
        @{ Id = '1GuSzwNvCQmhyv_qOaNyNjYeme_Y3ZS2r'; Relative = 'Training\HARn.zip'; Media = $true },
        @{ Id = '10h_RRoxwcoJubTrXhrYxlZn_7_mrd06t'; Relative = 'Training\HAU.zip'; Media = $true },
        @{ Id = '1JFG1tTsfzZR84XSwZ1GB6MkXj9UP8opw'; Relative = 'Testing\large_model_track_test.zip'; Media = $true }
    )
    $Failures = @()
    foreach ($File in $Files) {
        if ($SkipMedia -and $File.Media) { continue }
        $Destination = Join-Path $SourceRoot $File.Relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
        if (-not (Test-Path -LiteralPath $Destination)) {
            & $Python -m gdown $File.Id --output $Destination --continue
            if ($LASTEXITCODE -ne 0) { $Failures += $File.Relative }
        }
    }
}
else {
    $Hf = Join-Path $ProjectRoot '.venv\Scripts\hf.exe'
    $Includes = @(
        'Large-Model-Track/Training/training_qa.csv',
        'Large-Model-Track/Testing/test_qa.csv',
        'Large-Model-Track/Testing/sample_submission.csv'
    )
    if (-not $SkipMedia) {
        $Includes += @(
            'Large-Model-Track/Training/data/*.zip',
            'Large-Model-Track/Testing/data/*.zip',
            'Large-Model-Track/LMT_(IMU,Radar,Skeleton).zip'
        )
    }
    $Arguments = @(
        'download',
        'Kevin-Pal/CUHK-X_Large_Model_Track',
        '--repo-type', 'dataset',
        '--local-dir', $SourceRoot
    )
    foreach ($Include in $Includes) { $Arguments += @('--include', $Include) }
    & $Hf @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw 'Hugging Face download failed. Accept access and run hf auth login first.'
    }
}

function Find-One([string]$Name) {
    $Matches = @(Get-ChildItem -LiteralPath $SourceRoot -Recurse -File -Filter $Name)
    if ($Matches.Count -eq 0) { throw "Downloaded source does not contain $Name" }
    return $Matches[0].FullName
}

function Expand-Zip([string]$Archive, [string]$Destination) {
    $Tar = Get-Command 'tar.exe' -ErrorAction SilentlyContinue
    if ($null -ne $Tar) {
        & $Tar.Source -xf $Archive -C $Destination
        if ($LASTEXITCODE -ne 0) { throw "Could not extract $Archive with tar.exe" }
    }
    else {
        Expand-Archive -LiteralPath $Archive -DestinationPath $Destination -Force
    }
}

Copy-Item -LiteralPath (Find-One 'training_qa.csv') -Destination $RawTraining -Force
Copy-Item -LiteralPath (Find-One 'test_qa.csv') -Destination $RawTesting -Force
Copy-Item -LiteralPath (Find-One 'sample_submission.csv') -Destination $RawTesting -Force

if (-not $SkipMedia -and -not $SkipExtract) {
    foreach ($ArchiveName in @('HAU.zip', 'HARn.zip', 'large_model_track_test.zip')) {
        $Archive = Find-One $ArchiveName
        $Marker = Join-Path $MediaRoot ('.extracted-' + $ArchiveName)
        if (-not (Test-Path -LiteralPath $Marker)) {
            Write-Host "Extracting $ArchiveName ..."
            Expand-Zip $Archive $MediaRoot
            "source=$Archive`r`nextracted=$(Get-Date -Format o)" | Set-Content -Encoding utf8 $Marker
        }
    }
    $SensorArchiveMatches = @(Get-ChildItem -LiteralPath $SourceRoot -Recurse -File -Filter 'LMT_*.zip')
    if ($SensorArchiveMatches.Count -gt 0) {
        $SensorArchive = $SensorArchiveMatches[0].FullName
        $SensorMarker = Join-Path $SensorRoot '.extracted-LMT-sensors'
        if (-not (Test-Path -LiteralPath $SensorMarker)) {
            Write-Host 'Extracting IMU/radar/skeleton archive ...'
            Expand-Zip $SensorArchive $SensorRoot
            "source=$SensorArchive`r`nextracted=$(Get-Date -Format o)" | Set-Content -Encoding utf8 $SensorMarker
        }
    }
}

& $Python -m cuhkx.cli info
if ($LASTEXITCODE -ne 0) { throw 'Dataset validation failed.' }

if ($Failures.Count -gt 0) {
    throw "Google Drive quota blocked: $($Failures -join ', '). Retry later or use -Source HuggingFace."
}
Write-Host "Dataset ready under $DataRoot"
