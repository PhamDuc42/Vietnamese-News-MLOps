$ErrorActionPreference = "Stop"

$Root = "C:\AI\Vietnamese-News-MLOps"
$Dvc = "$Root\venv\Scripts\dvc.exe"
$LogDir = "$Root\logs\automation"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$LogFile = "$LogDir\weekly_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"

Start-Transcript -Path $LogFile

try {
    Set-Location $Root

    if (!(Test-Path $Dvc)) {
        throw "DVC executable not found."
    }

    Write-Host "Starting isolated VnExpress weekly retraining..."

    & $Dvc repro -s ".\experiments\vnexpress_pipeline\dvc.yaml:train_evaluate"

    if ($LASTEXITCODE -ne 0) {
        throw "DVC retraining failed with exit code $LASTEXITCODE"
    }

    Write-Host "WEEKLY RETRAINING COMPLETED SUCCESSFULLY."
}
catch {
    Write-Host "WEEKLY RETRAINING FAILED: $_" -ForegroundColor Red
    exit 1
}
finally {
    Stop-Transcript
}
