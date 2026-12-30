# Registers (or replaces) the futures paper task for the current user. It runs 5 minutes past every hour, so any
# candle size or decision interval set in configs\futures.yaml works; runs without a new candle trade nothing.
# Remove it with:  Unregister-ScheduledTask -TaskName "QuantBot Futures Paper" -Confirm:$false
$action = New-ScheduledTaskAction -Execute "conhost.exe" `
    -Argument "--headless powershell.exe -NoProfile -ExecutionPolicy Bypass -File run_futures_paper.ps1" `
    -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(5) -RepetitionInterval (New-TimeSpan -Hours 1)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 20)
Register-ScheduledTask -TaskName "QuantBot Futures Paper" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Futures paper cycle (simulated money). Log: logs\futures_paper.log" -Force |
    Select-Object TaskName, State
