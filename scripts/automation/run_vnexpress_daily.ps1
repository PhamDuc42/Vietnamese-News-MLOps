$ErrorActionPreference = "Stop"

$Root = "C:\AI\Vietnamese-News-MLOps"
$Python = "$Root\venv\Scripts\python.exe"
$LogDir = "$Root\logs\automation"
$Collector = "$Root\src\data\collectors\vnexpress_collector.py"
$Validator = "$Root\src\data\validators\validate_vnexpress.py"
$CandidateBuilder = "$Root\src\data\validators\build_vnexpress_candidate.py"
$DatasetBuilder = "$Root\src\data\validators\build_vnexpress_experimental_train.py"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = "$LogDir\daily_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"

Start-Transcript -Path $LogFile

function Invoke-ProjectPython {
    param(
        [string]$Script,
        [string[]]$Arguments = @()
    )

    Write-Host "`n========== RUNNING: $Script =========="

    & $Python $Script @Arguments

    if ($LASTEXITCODE -ne 0) {
        throw "Python script failed: $Script (exit code $LASTEXITCODE)"
    }
}

try {
    Set-Location $Root

    if (!(Test-Path $Python)) {
        throw "Python executable not found."
    }

    # 1. Collect
    Invoke-ProjectPython $Collector @(
        "--target", "20000",
        "--max-pages-per-category", "10",
        "--max-new-articles", "0"
    )

    # 2. Find latest collector manifest
    $manifestFile = Get-ChildItem "$Root\data\external\vnexpress\metadata" `
        -Filter "vnexpress_paginated_manifest_*.json" |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1

    if (!$manifestFile) {
        throw "Collector manifest not found."
    }

    $manifest = Get-Content $manifestFile.FullName -Raw |
        ConvertFrom-Json

    $dailyFile = $manifest.daily_output_file

    if ([string]::IsNullOrWhiteSpace($dailyFile)) {
        throw "Daily output file missing from manifest."
    }

    if (![System.IO.Path]::IsPathRooted($dailyFile)) {
        $dailyFile = Join-Path $Root $dailyFile
    }

    # Skip downstream stages if no new articles
    if (!(Test-Path $dailyFile) -or (Get-Item $dailyFile).Length -eq 0) {
        Write-Host "No new articles. Skipping downstream stages."
        return
    }

    # 3. Validate only today's batch
    Invoke-ProjectPython $Validator @("--input", $dailyFile)

    # 4. Build cumulative Candidate
    Invoke-ProjectPython $CandidateBuilder

    # 5. Build isolated Experimental Train
    Invoke-ProjectPython $DatasetBuilder

    Write-Host "`nDAILY PIPELINE COMPLETED SUCCESSFULLY."

}
catch {
    Write-Host "`nDAILY PIPELINE FAILED: $_" -ForegroundColor Red
    exit 1
}
finally {
    Stop-Transcript
}
