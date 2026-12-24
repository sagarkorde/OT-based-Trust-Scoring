# Run one OT-Shield task with the laptop profile, in the conda env made by setup.ps1. Works from the folder that holds
# setup.ps1 and from inside the repository (repo\scripts\windows\run.ps1).
#     powershell -ExecutionPolicy Bypass -File .\run.ps1 followup       (all runs planned after the first draft)
#     powershell -ExecutionPolicy Bypass -File .\run.ps1 followup 6     (only step 6 of them)
#     powershell -ExecutionPolicy Bypass -File .\run.ps1 gates
#     powershell -ExecutionPolicy Bypass -File .\run.ps1 gates G1 G4      (only some gates)
#     powershell -ExecutionPolicy Bypass -File .\run.ps1 e1
# Tasks: test, smoke, gates, gate-check, e1, e2, e3, e4, latency, tables, figures, refs, all, followup
# Before each run the code is updated to the version published on GitHub. Files in repo\results are never touched by
# the update; other files changed on this computer are first saved as a patch in logs\.
# Output streams to the console and to repo\logs\<task>_<time>.log; results land in repo\results\.
# The laptop profile caps the run at 50 GB RAM (OT_MAX_RAM_GB) and loads models in 4-bit.
param([Parameter(Mandatory = $true)][string]$Task, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (Test-Path (Join-Path $Root "..\..\tasks.py")) {       # started from inside the repository
    $Repo = (Resolve-Path (Join-Path $Root "..\..")).Path
    $Root = Split-Path -Parent $Repo
}
else { $Repo = Join-Path $Root "repo" }
$Py = (Get-Content (Join-Path $Root "logs\setup_report.json") -Raw | ConvertFrom-Json).python
if (-not $Py) { throw "Run setup.ps1 first." }
$env:PYTHONUTF8 = "1"
Push-Location $Repo
try {
    # Windows PowerShell 5.1 turns anything a program writes to stderr into a fatal error when
    # $ErrorActionPreference is "Stop" and the stream is redirected, so native tools run under
    # "Continue" with their streams untouched, and only their exit codes are checked.
    $ErrorActionPreference = "Continue"
    # A plain `git pull` refuses to run once an experiment has written into a tracked results file, so the update
    # leaves results alone: move to the published commit without touching files, then restore everything else.
    git fetch -q origin
    if ($LASTEXITCODE -eq 0) {
        git diff --quiet HEAD -- . ":(exclude)results"
        if ($LASTEXITCODE -ne 0) {
            $Patch = Join-Path $Root ("logs\local_changes_" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".patch")
            git diff --output="$Patch" HEAD -- . ":(exclude)results"
            Write-Host "Local changes to the code were saved to $Patch before the update."
        }
        git reset -q origin/main
        git restore -- . ":(exclude)results"
        Write-Host ("Code version: " + (git log -1 --format="%h %cd" --date=short))
    }
    else { Write-Host "GitHub could not be reached: running the code as it is on this computer." }
    & $Py -m pip install -q --disable-pip-version-check -r requirements-windows.txt
    if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }
    $extra = @()
    if ((@("gates", "followup") -contains $Task) -and $Rest) { $extra = @("--only") + $Rest }
    & $Py tasks.py $Task --profile laptop @extra
    exit $LASTEXITCODE
}
finally { Pop-Location }
