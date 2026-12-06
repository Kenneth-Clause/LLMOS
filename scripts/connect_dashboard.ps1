param(
    [string]$RemoteHost = $env:REMOTE_HOST,
    [int]$Port = 8000,
    [int]$QwenPort = 8080
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$DotEnvPath = Join-Path $RepoRoot ".env"

if ([string]::IsNullOrWhiteSpace($RemoteHost) -and (Test-Path $DotEnvPath)) {
    Get-Content $DotEnvPath | ForEach-Object {
        if ($_ -match '^\s*REMOTE_HOST\s*=\s*(.*)\s*$') {
            $RemoteHost = $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
}

if ([string]::IsNullOrWhiteSpace($RemoteHost)) {
    throw "Pass -RemoteHost <ssh-host> or set REMOTE_HOST in .env"
}

Write-Host "Forwarding ${RemoteHost} -> http://127.0.0.1:${Port} (dashboard) and :${QwenPort} (llama-server)..."
Write-Host "Press Ctrl+C to close the tunnel."
ssh -o ServerAliveInterval=30 -N -L "${Port}:127.0.0.1:${Port}" -L "${QwenPort}:127.0.0.1:${QwenPort}" $RemoteHost
