# Daily Engine 1 paper cycle (internal paper broker, no real money).
# Started by the Windows scheduled task "QuantBot Paper Cycle" at 08:20 local (00:20 UTC),
# after the 00:00 UTC daily close. Output is appended to logs\paper.log.
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null
$env:PYTHONPATH = "src"
$log = Join-Path $PSScriptRoot "logs\paper.log"
"===== $(Get-Date -Format o) =====" | Out-File -FilePath $log -Append -Encoding utf8
& "$PSScriptRoot\.venv\Scripts\python.exe" -W ignore -m quantbot.paper_runner --broker internal *>&1 |
    Out-File -FilePath $log -Append -Encoding utf8
"exit code: $LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
