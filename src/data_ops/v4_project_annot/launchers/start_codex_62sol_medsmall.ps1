$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

$LogDir = 'E:\oxme\datasets\v4_project_corpus\validation_logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir '_supervisor_codex_62sol.log'

Write-Host "=== OXME v4.1 Codex 6.2-sol Med+Small Sweep (2x gpt-6.2-sol low, Compact-Turns, Plus Safe Pace) ===" -ForegroundColor Cyan
Write-Host "LogFile: $LogPath" -ForegroundColor Gray

& 'E:\oxme\.venv\Scripts\python.exe' -u 'E:\oxme\src\data_ops\v4_project_annot\dispatch_codex_pilot.py' `
  --harness codex `
  --model gpt-6.2-sol `
  --effort low `
  --state-tag codex_62sol `
  --scale-queue `
  --med-small-only `
  --compact-turns `
  --run-batch `
  --concurrency 2 `
  --poll-sec 20 `
  --timeout-sec 1500 `
  --max-retries 1 `
  --export-every 25 `
  --stagger-sec 6.0 2>&1 | Tee-Object -FilePath $LogPath -Append

Write-Host "`n=== Codex 6.2-sol Supervisor exited with code $LASTEXITCODE ===" -ForegroundColor Yellow
