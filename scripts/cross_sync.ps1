param(
    [switch]$RunTests
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot
try {
    Write-Host "Fetching origin..."
    git fetch origin --prune
    if ($LASTEXITCODE -ne 0) { throw "git fetch failed" }

    $currentBranch = (git rev-parse --abbrev-ref HEAD).Trim()
    if ($currentBranch -eq "main") {
        Write-Host "Updating main from origin/main..."
        git pull --ff-only origin main
        if ($LASTEXITCODE -ne 0) { throw "git pull --ff-only failed" }
    }

    $selfBranches = git branch -r --list "origin/self/*"
    if ($selfBranches) {
        Write-Host "Remote self-rewrite branches available for review:"
        $selfBranches | ForEach-Object { Write-Host "  $_" }
    }
    else {
        Write-Host "No remote self/* branches."
    }

    if ($RunTests) {
        python -m pytest -q
        if ($LASTEXITCODE -ne 0) { throw "pytest failed" }
    }
}
finally {
    Pop-Location
}
