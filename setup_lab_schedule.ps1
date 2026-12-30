# Registers (or replaces) the lab task for the current user: 2 minutes past every hour, without a visible window.
# Remove it with:  Unregister-ScheduledTask -TaskName "QuantBot Lab" -Confirm:$false
$action = New-ScheduledTaskAction -Execute "conhost.exe" `
    -Argument "--headless powershell.exe -NoProfile -ExecutionPolicy Bypass -File run_lab.ps1" `
    -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(2) -RepetitionInterval (New-TimeSpan -Hours 1)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 20)
Register-ScheduledTask -TaskName "QuantBot Lab" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Strategy lab paper cycle (simulated money). Log: logs\lab.log" -Force |
    Select-Object TaskName, State
