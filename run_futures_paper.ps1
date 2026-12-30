# One futures paper cycle (simulated money; no orders are sent anywhere).
# Output is appended to logs\futures_paper.log. Settings: configs\futures.yaml.
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null
$env:PYTHONPATH = "src"
$log = Join-Path $PSScriptRoot "logs\futures_paper.log"
"===== $(Get-Date -Format o) =====" | Out-File -FilePath $log -Append -Encoding utf8
& "$PSScriptRoot\.venv\Scripts\python.exe" -W ignore -m quantbot.futures paper *>&1 |
    Out-File -FilePath $log -Append -Encoding utf8
$code = $LASTEXITCODE
"exit code: $code" | Out-File -FilePath $log -Append -Encoding utf8
exit $code
