param(
    [int]$StopAfterPasses = 0
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

$LogDir = 'E:\oxme\datasets\v4_project_corpus\validation_logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir '_supervisor_agy.log'

Write-Host "=== OXME v4.1 AGY Large-Board Supervisor (gemini-4-neon-high, 6x, --large-only, cap=$StopAfterPasses) ===" -ForegroundColor Cyan
Write-Host "LogFile: $LogPath" -ForegroundColor Gray

& 'E:\oxme\.venv\Scripts\python.exe' -u 'E:\oxme\src\data_ops\v4_project_annot\dispatch_codex_pilot.py' `
  --harness agy `
  --model gemini-4-neon-high `
  --scale-queue `
  --large-only `
  --stop-after-passes $StopAfterPasses `
  --run-batch `
  --concurrency 6 `
  --poll-sec 20 `
  --timeout-sec 1800 `
  --max-retries 1 `
  --export-every 15 `
  --stagger-sec 4.0 2>&1 | Tee-Object -FilePath $LogPath -Append

Write-Host "`n=== AGY Supervisor exited with code $LASTEXITCODE ===" -ForegroundColor Yellow
