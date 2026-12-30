# One lab cycle (simulated money; no orders are sent anywhere), then a refresh of the online dashboard if it is set up.
# Output is appended to logs\lab.log.
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null
$env:PYTHONPATH = "src"
$log = Join-Path $PSScriptRoot "logs\lab.log"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"
"===== $(Get-Date -Format o) =====" | Out-File -FilePath $log -Append -Encoding utf8
& $py -W ignore -m quantbot.lab paper *>&1 | Out-File -FilePath $log -Append -Encoding utf8
$code = $LASTEXITCODE
"exit code: $code" | Out-File -FilePath $log -Append -Encoding utf8
# Once a week this proposes and tests new challengers; in other hours it returns at once.
& $py -W ignore -m quantbot.lab evolve *>&1 | Out-File -FilePath $log -Append -Encoding utf8
$evolve = $LASTEXITCODE
"evolve exit code: $evolve" | Out-File -FilePath $log -Append -Encoding utf8
if ($code -eq 0) { $code = $evolve }
& $py -W ignore -m quantbot.site publish *>&1 | Out-File -FilePath $log -Append -Encoding utf8
exit $code
