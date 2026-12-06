param(
    [string]$RemoteHost = $env:REMOTE_HOST,
    [string]$RemotePath = $env:REMOTE_PATH
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$DotEnvPath = Join-Path $RepoRoot ".env"

if ((Test-Path $DotEnvPath) -and ([string]::IsNullOrWhiteSpace($RemoteHost) -or [string]::IsNullOrWhiteSpace($RemotePath))) {
    Get-Content $DotEnvPath | ForEach-Object {
        if ($_ -match '^\s*([^#=\s]+)\s*=\s*(.*)\s*$') {
            $k = $Matches[1]
            $v = $Matches[2].Trim().Trim('"').Trim("'")
            if ($k -eq "REMOTE_HOST" -and [string]::IsNullOrWhiteSpace($RemoteHost)) { $RemoteHost = $v }
            if ($k -eq "REMOTE_PATH" -and [string]::IsNullOrWhiteSpace($RemotePath)) { $RemotePath = $v }
        }
    }
}

if ([string]::IsNullOrWhiteSpace($RemoteHost) -or [string]::IsNullOrWhiteSpace($RemotePath)) {
    throw "Pass -RemoteHost and -RemotePath or set REMOTE_HOST and REMOTE_PATH in .env"
}

$ArchiveName = "llmos-sync.tar"
$LocalArchive = Join-Path $env:TEMP $ArchiveName
$RemoteArchive = "$RemotePath\$ArchiveName"

if (Test-Path $LocalArchive) {
    Remove-Item -Force $LocalArchive
}

Write-Host "Packing repository archive..."
Push-Location $RepoRoot
try {
    tar `
        --exclude="target" `
        --exclude="kernel/target" `
        --exclude=".venv" `
        --exclude="__pycache__" `
        --exclude=".pytest_cache" `
        --exclude="*.db" `
        --exclude="*.db-wal" `
        --exclude="*.db-shm" `
        --exclude=".env" `
        --exclude="*.gguf" `
        --exclude="bin" `
        --exclude="models" `
        --exclude="data" `
        --exclude=".git" `
        -cf $LocalArchive .

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create local archive $LocalArchive"
    }
}
finally {
    Pop-Location
}

try {
    Write-Host "Ensuring remote directory $RemotePath on $RemoteHost..."
    ssh $RemoteHost "if not exist `"$RemotePath`" mkdir `"$RemotePath`""
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to prepare remote directory on $RemoteHost"
    }

    Write-Host "Copying archive to ${RemoteHost}:${RemoteArchive}..."
    $ScpRemotePath = ($RemotePath -replace '\\', '/') + "/$ArchiveName"
    scp $LocalArchive "${RemoteHost}:${ScpRemotePath}"
    if ($LASTEXITCODE -ne 0) {
        throw "scp transfer failed"
    }

    Write-Host "Extracting archive on $RemoteHost..."
    ssh $RemoteHost "cd /d `"$RemotePath`" && tar -xf `"$ArchiveName`" && del `"$ArchiveName`""
    if ($LASTEXITCODE -ne 0) {
        throw "Remote tar extraction failed on $RemoteHost"
    }
}
finally {
    if (Test-Path $LocalArchive) {
        Remove-Item -Force $LocalArchive
    }
}

Write-Host "Sync complete."
