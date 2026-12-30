$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

$LogDir = 'E:\oxme\datasets\v4_project_corpus\validation_logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir '_supervisor_reverse_audit_sol.log'

Write-Host "=== OXME v4.1 Reverse Blind Cross-Audit (20 Astra Boards <=160 comps, 2x gpt-6.2-sol low compact — Plus Safe Pace) ===" -ForegroundColor Cyan
Write-Host "LogFile: $LogPath" -ForegroundColor Gray

& 'E:\oxme\.venv\Scripts\python.exe' -u 'E:\oxme\src\data_ops\v4_project_annot\run_cross_audit.py' `
  --reverse-engine codex_62sol `
  --per-engine 20 `
  --max-comps 160 `
  --compact-turns `
  --concurrency 2 `
  --model gpt-6.2-sol `
  --effort low `
  --poll-sec 20 `
  --timeout-sec 1500 `
  --max-retries 1 2>&1 | Tee-Object -FilePath $LogPath -Append

Write-Host "`n=== Reverse Audit (6.2-sol) exited with code $LASTEXITCODE ===" -ForegroundColor Yellow
