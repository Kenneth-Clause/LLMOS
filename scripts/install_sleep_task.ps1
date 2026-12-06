param(
    [string]$TaskName = "NeuroOS-NightlySleep",
    [string]$TriggerTime = "03:00"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$SleepScript = Join-Path $RepoRoot "scripts\nightly_sleep.py"

if (-not (Test-Path $PythonExe)) {
    throw "Virtualenv Python not found at $PythonExe"
}

$Action = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument "`"$SleepScript`" --db `"$RepoRoot\data\neuro_os.db`" --lookback-hours 24" `
    -WorkingDirectory $RepoRoot

$Trigger = New-ScheduledTaskTrigger -Daily -At $TriggerTime

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Description "Nightly neuro-os Claude memory consolidation and log review." `
    -Force | Out-Null

Write-Host "Registered scheduled task '$TaskName' daily at $TriggerTime."
