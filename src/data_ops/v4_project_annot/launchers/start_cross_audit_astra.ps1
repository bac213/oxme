$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

$LogDir = 'E:\oxme\datasets\v4_project_corpus\validation_logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir '_supervisor_cross_audit.log'

Write-Host "=== OXME v4.1 Blind Cross-Audit Calibrator (6x gpt-6.3-astra high, 60 Anchors: 20 AGY + 20 Web + 20 6.2-sol) ===" -ForegroundColor Cyan
Write-Host "LogFile: $LogPath" -ForegroundColor Gray

& 'E:\oxme\.venv\Scripts\python.exe' -u 'E:\oxme\src\data_ops\v4_project_annot\run_cross_audit.py' `
  --per-engine 20 `
  --concurrency 6 `
  --model gpt-6.3-astra `
  --effort high `
  --poll-sec 20 `
  --timeout-sec 1800 `
  --max-retries 1 2>&1 | Tee-Object -FilePath $LogPath -Append

Write-Host "`n=== Cross-Audit Calibrator exited with code $LASTEXITCODE ===" -ForegroundColor Yellow
