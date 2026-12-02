param(
    [string]$Mode = "all",
    [string]$FromDate = "",
    [switch]$AutoCatchup = $true,
    [switch]$PushToGit = $true
)

$ErrorActionPreference = "Continue"
$RepoRoot = "c:\developer\SMP"
$LogFile = Join-Path $RepoRoot "data\processed\agentic_smp\local_collect.log"

Set-Location $RepoRoot
$env:PYTHONIOENCODING = "utf-8"

$StartTime = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $LogFile -Value "=== [$StartTime] Start lightweight collect (mode=$Mode, from=$FromDate, auto=$AutoCatchup) ===" -Encoding UTF8

# 원격 최신 커밋과 충돌하지 않도록 시작 전 가볍게 동기화
git pull --rebase --autostash origin main 2>&1 | Out-File -FilePath $LogFile -Append -Encoding UTF8

$ArgsList = @("-W", "ignore", "-m", "agentic_smp.src.cloud_collect", "--mode", $Mode)
if ($FromDate -ne "") {
    $ArgsList += @("--from-date", $FromDate)
} elseif ($AutoCatchup) {
    $ArgsList += @("--auto-catchup")
}

python @ArgsList 2>&1 | Out-File -FilePath $LogFile -Append -Encoding UTF8
$PyExit = $LASTEXITCODE

if ($PushToGit) {
    git add `
        data/raw/api/smp_forecast `
        data/raw/api/kpx_sukub `
        data/raw/api/kpx_jeju_sukub `
        data/raw/api/kpx_pv_region `
        data/raw/api/mid_fcst `
        data/raw/api/epsis_fuel_cost `
        data/raw/api/epsis_capacity `
        data/raw/api/kogas_gas_tariff `
        data/raw/api/holidays `
        data/raw/api/kma_afs `
        data/raw/api/openmeteo `
        data/raw/api/openmeteo_jeju `
        data/raw/surge_extra `
        data/processed/agentic_smp/last_cloud_collection.json 2>$null

    git diff --cached --quiet
    if ($LASTEXITCODE -ne 0) {
        $NowKst = Get-Date -Format "yyyy-MM-dd HH:mm KST"
        git commit -m "data: local lightweight collect ($Mode) $NowKst" 2>&1 | Out-File -FilePath $LogFile -Append -Encoding UTF8
        git pull --rebase --autostash origin main 2>&1 | Out-File -FilePath $LogFile -Append -Encoding UTF8
        git push origin HEAD:main 2>&1 | Out-File -FilePath $LogFile -Append -Encoding UTF8
    }
}

$EndTime = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $LogFile -Value "=== [$EndTime] Finished (python_exit=$PyExit) ===" -Encoding UTF8
exit $PyExit
