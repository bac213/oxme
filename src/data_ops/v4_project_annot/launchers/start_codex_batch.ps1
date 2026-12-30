$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

$LogDir = 'E:\oxme\datasets\v4_project_corpus\validation_logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir '_supervisor_codex.log'

Write-Host "=== OXME v4.1 Codex Large-Board Supervisor (6x gpt-6.3-astra high, Permissive-Only, Quota-Aware) ===" -ForegroundColor Cyan
Write-Host "LogFile: $LogPath" -ForegroundColor Gray

& 'E:\oxme\.venv\Scripts\python.exe' -u 'E:\oxme\src\data_ops\v4_project_annot\dispatch_codex_pilot.py' `
  --harness codex `
  --model gpt-6.3-astra `
  --effort high `
  --scale-queue `
  --large-only `
  --run-batch `
  --concurrency 6 `
  --poll-sec 20 `
  --timeout-sec 1800 `
  --max-retries 1 `
  --export-every 15 `
  --stagger-sec 4.0 2>&1 | Tee-Object -FilePath $LogPath -Append

Write-Host "`n=== Codex Supervisor exited with code $LASTEXITCODE ===" -ForegroundColor Yellow
