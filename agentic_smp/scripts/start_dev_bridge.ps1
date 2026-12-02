<#
.SYNOPSIS
    n8n Cloud에서 로컬 agentic_smp FastAPI 서버를 호출하기 위한 개발용 브릿지 실행 스크립트.
.EXAMPLE
    .\agentic_smp\scripts\start_dev_bridge.ps1
    .\agentic_smp\scripts\start_dev_bridge.ps1 -Port 8000 -WithTunnel
#>
param(
    [int]$Port = 8000,
    [switch]$WithTunnel
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot

Write-Host "[1/2] Starting Agentic SMP FastAPI bridge on http://127.0.0.1:$Port ..." -ForegroundColor Cyan

if ($WithTunnel) {
    $cf = Get-Command cloudflared -ErrorAction SilentlyContinue
    if (-not $cf) {
        Write-Host "cloudflared가 설치되어 있지 않습니다." -ForegroundColor Yellow
        Write-Host "설치 명령: winget install --id Cloudflare.cloudflared -e" -ForegroundColor Yellow
        Write-Host "우선 로컬 FastAPI 서버만 실행합니다." -ForegroundColor Yellow
        python -m uvicorn agentic_smp.src.api_server:app --host 127.0.0.1 --port $Port --reload
        exit $LASTEXITCODE
    }

    $apiProc = Start-Process -FilePath "python" -ArgumentList @("-m", "uvicorn", "agentic_smp.src.api_server:app", "--host", "127.0.0.1", "--port", "$Port", "--reload") -PassThru
    Write-Host "[2/2] Opening Cloudflare Quick Tunnel (Ctrl+C로 종료)..." -ForegroundColor Green
    Write-Host "출력되는 https://*.trycloudflare.com 주소를 n8n 워크플로우 api_base_url에 붙여넣으세요." -ForegroundColor Green
    try {
        & $cf.Source tunnel --url "http://127.0.0.1:$Port"
    }
    finally {
        if ($apiProc -and -not $apiProc.HasExited) {
            Stop-Process -Id $apiProc.Id -Force
        }
    }
}
else {
    Write-Host "팁: n8n Cloud에서 로컬 서버로 접속하려면 -WithTunnel 옵션을 붙이세요." -ForegroundColor DarkGray
    python -m uvicorn agentic_smp.src.api_server:app --host 127.0.0.1 --port $Port --reload
}
