# Registers (or replaces) the daily paper-cycle task for the current user: 08:20 local = 00:20 UTC in UTC+8.
# Remove it with:  Unregister-ScheduledTask -TaskName "QuantBot Paper Cycle" -Confirm:$false
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File run_paper.ps1" -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Daily -At "08:20"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName "QuantBot Paper Cycle" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Engine 1 paper cycle (internal paper broker, no real money). Log: logs\paper.log" -Force |
    Select-Object TaskName, State
