$TaskName = "SMP_Lightweight_Collect"
$ScriptPath = "c:\developer\SMP\agentic_smp\scripts\run_local_collect.ps1"

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$ScriptPath`" -Mode all -AutoCatchup -PushToGit"

$Trigger1510 = New-ScheduledTaskTrigger -Daily -At "15:10"
$Trigger2120 = New-ScheduledTaskTrigger -Daily -At "21:20"
$TriggerLogon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$TriggerLogon.Delay = "PT2M"

$Principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger @($Trigger1510, $Trigger2120, $TriggerLogon) `
    -Principal $Principal `
    -Settings $Settings `
    -Description "경량 SMP 공공데이터 자동 수집(ML 추론 제외). 매일 15:10/21:20 및 PC 켜짐(로그온·누락보충) 시 자동 이어받기 후 GitHub 푸시." `
    -Force | Out-Null

Get-ScheduledTask -TaskName $TaskName | Select-Object TaskName, State, @{N='StartWhenAvailable';E={$_.Settings.StartWhenAvailable}}
