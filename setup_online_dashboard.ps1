# One-time setup of the online dashboard on Vercel. Run it yourself: it asks you to sign in to your own account.
# The project is locked to your Vercel login before anything is uploaded, and run_lab.ps1 refreshes it afterwards.
param([string]$Name = "quant-bot-dashboard")
$cli = "vercel@69"
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
Set-Location -LiteralPath (Join-Path $PSScriptRoot "site")
function Invoke-Vercel { npx.cmd --yes $cli @args; if ($LASTEXITCODE -ne 0) { throw "vercel $($args[0]) did not finish." } }

Write-Host "`n1/4  Sign in to Vercel"
Invoke-Vercel login
Write-Host "`n2/4  Create the project and lock it to your login"
Invoke-Vercel project create $Name
Invoke-Vercel project protection enable $Name --vercel-authentication --deployment-type all
Invoke-Vercel link --yes --project $Name
if (Test-Path .env.local) { Remove-Item .env.local }   # a temporary token this site does not use
Write-Host "`n3/4  Upload the empty page"
if (Test-Path data.json) { Remove-Item data.json }     # a generated file; rebuilt when publishing
Invoke-Vercel deploy --prod --yes
$url = (Read-Host "Paste the site's production address (https://....vercel.app)").Trim().TrimEnd("/")
if ($url -notmatch '^https://[a-z0-9.-]+\.vercel\.app$') { throw "That is not an https://....vercel.app address." }
Set-Content -Path .vercel\dashboard_url.txt -Value $url -Encoding ascii

Write-Host "`n4/4  Check the lock and publish"
Set-Location -LiteralPath $PSScriptRoot
& .\.venv\Scripts\python.exe -W ignore -m quantbot.site publish
if ($LASTEXITCODE -eq 0) { Write-Host "`nDone. Open $url on any device and sign in to Vercel." }
