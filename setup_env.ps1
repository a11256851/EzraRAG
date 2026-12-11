$ErrorActionPreference = "Continue"
# 關閉進度條 UI 刷新以大幅加快下載速度，並確保舊版 Windows 支援 TLS 1.2
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

Write-Host "=== Step 1: Checking uv installation ===" -ForegroundColor Cyan
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCmd) {
    $uv = $uvCmd.Source
    Write-Host "Found existing uv at: $uv" -ForegroundColor Gray
} else {
    $uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (-not (Test-Path $uv)) {
        Write-Host "uv not found, installing uv..." -ForegroundColor Yellow
        irm https://astral.sh/uv/install.ps1 | iex
    }
}

Write-Host "=== Step 2: Preparing portable Python 3.11 ===" -ForegroundColor Cyan
$pyDir = Join-Path $PSScriptRoot ".python"
$pyExe = Join-Path $pyDir "python.exe"

if (-not (Test-Path $pyExe)) {
    if (Test-Path $pyDir) { Remove-Item $pyDir -Recurse -Force }
    New-Item -ItemType Directory -Path $pyDir -Force | Out-Null

    $zipPath = Join-Path $env:TEMP "python-3.11.9-embed-amd64.zip"
    Write-Host "Downloading Python 3.11.9 embeddable package..." -ForegroundColor Yellow
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip" -OutFile $zipPath

    Write-Host "Extracting portable Python..." -ForegroundColor Gray
    Expand-Archive -Path $zipPath -DestinationPath $pyDir -Force
    Remove-Item $zipPath -Force

    $pthFile = Get-ChildItem -Path $pyDir -Filter "python*._pth" | Select-Object -First 1
    if ($pthFile) {
        (Get-Content $pthFile.FullName) -replace "#import site", "import site" | Set-Content $pthFile.FullName
    }
}

Write-Host "=== Step 3: Running uv sync ===" -ForegroundColor Cyan
$logFile = Join-Path $PSScriptRoot "install_uv.log"
cmd /c "`"$uv`" sync --python `"$pyExe`" --no-dev 2>&1" | Tee-Object -FilePath $logFile
$code = $LASTEXITCODE

Write-Host "=== Done (Exit Code: $code) ===" -ForegroundColor Green
Read-Host "Press Enter to close this window..."
exit $code