$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

$LogDir = 'E:\oxme\datasets\v4_project_corpus\gemini_web'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogPath = Join-Path $LogDir 'cdp_runner.log'

Write-Host "=== OXME v4.1 Gemini Web Wave 2 CDP Runner (Tasks + Neon, up to 600 medium boards) ===" -ForegroundColor Cyan
Write-Host "LogFile: $LogPath" -ForegroundColor Gray

& 'E:\oxme\.venv\Scripts\python.exe' -u 'E:\oxme\src\data_ops\v4_project_annot\run_gemini_web_cdp.py' `
  --ui-mode tasks `
  --max-boards 600 `
  --export-every 10 `
  --cooldown-sec 10 `
  --max-wait-sec 720 2>&1 | Tee-Object -FilePath $LogPath -Append

Write-Host "`n=== Gemini Web Wave 2 exited with code $LASTEXITCODE ===" -ForegroundColor Yellow
