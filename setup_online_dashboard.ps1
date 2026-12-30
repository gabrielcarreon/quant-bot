# One-time setup of the online dashboard on Vercel. Run it yourself: it asks you to sign in to your own account.
# Nothing about the paper accounts is uploaded until the site is confirmed to be locked.
$ErrorActionPreference = "Stop"
$cli = "vercel@69"
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
Set-Location -LiteralPath (Join-Path $PSScriptRoot "site")

Write-Host "`n1/4  Sign in to Vercel"
npx.cmd --yes $cli login
if ($LASTEXITCODE -ne 0) { throw "Sign-in did not finish." }

Write-Host "`n2/4  Create the project with an empty page. Accept the defaults; suggested name: quant-bot-dashboard"
if (Test-Path data.json) { Remove-Item data.json }   # a generated file; rebuilt when publishing
npx.cmd --yes $cli deploy --prod
if ($LASTEXITCODE -ne 0) { throw "The first deployment did not finish." }

Write-Host "`n3/4  Lock the site so that only you can open it:"
Write-Host "     vercel.com > your project > Settings > Deployment Protection > Vercel Authentication"
Write-Host "     Turn it on, choose 'All Deployments', and save."
$url = (Read-Host "     Then paste the site's address (https://....vercel.app)").Trim().TrimEnd("/")
if ($url -notmatch '^https://[a-z0-9.-]+\.vercel\.app$') { throw "That is not an https://....vercel.app address." }
New-Item -ItemType Directory -Force -Path .vercel | Out-Null
Set-Content -Path .vercel\dashboard_url.txt -Value $url -Encoding ascii

Write-Host "`n4/4  Check the lock and publish"
Set-Location -LiteralPath $PSScriptRoot
& .\.venv\Scripts\python.exe -W ignore -m quantbot.site publish
if ($LASTEXITCODE -eq 0) { Write-Host "`nDone. Open $url on any device and sign in to Vercel." }
