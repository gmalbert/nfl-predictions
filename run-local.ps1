# run-local.ps1
$FrontendPath = Join-Path $PSScriptRoot 'web'
if (-not (Test-Path (Join-Path $FrontendPath 'node_modules/.package-lock.json'))) {
    npm --prefix $FrontendPath ci
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

npm --prefix $FrontendPath run dev -- --open
