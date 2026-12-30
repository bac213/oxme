$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'

Write-Host "=================================================================" -ForegroundColor Green
Write-Host "  OXME v4.1 Plus Subscription Chain (gpt-6.2-sol low, compact)" -ForegroundColor Green
Write-Host "  Phase 1: 20-board Reverse Blind Cross-Audit on Astra boards" -ForegroundColor Cyan
Write-Host "  Phase 2: Med-First -> Small Full Sweep (auto-stops on quota)" -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Green

& 'E:\oxme\src\data_ops\v4_project_annot\start_reverse_audit_sol_plus.ps1'
Write-Host "`n>>> Phase 1 (Reverse Blind Cross-Audit) finished with exit=$LASTEXITCODE. Starting Phase 2 (Med+Small Sweep)...`n" -ForegroundColor Yellow

& 'E:\oxme\src\data_ops\v4_project_annot\start_codex_62sol_medsmall.ps1'
Write-Host "`n=== Plus Subscription Chain Complete (exit=$LASTEXITCODE) ===" -ForegroundColor Green
