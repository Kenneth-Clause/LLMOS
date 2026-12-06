param(
    [switch]$Stop,
    [string]$HfRepo = "ggml-org/Qwen3-VL-2B-Instruct-GGUF",
    [string]$QwenModel = "Qwen3-VL-2B-Instruct",
    [int]$Port = 8000,
    [int]$QwenPort = 8080,
    [int]$CtxSize = 8192,
    [int]$Ngl = 99,
    [string]$TaskName = "NeuroOS-LiveSession"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DataDir = Join-Path $RepoRoot "data"
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

function Stop-NeuroSession {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "runtime\.live" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

if ($Stop) {
    Stop-NeuroSession
    Write-Host "Stopped NeuroOS live session."
    exit 0
}

$LlamaBin = Join-Path $RepoRoot "bin\llama-server\llama-server.exe"
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $LlamaBin)) {
    throw "llama-server.exe not found at $LlamaBin"
}
if (-not (Test-Path $PythonExe)) {
    throw "Virtualenv Python not found at $PythonExe"
}

Stop-NeuroSession

$RunnerScript = Join-Path $DataDir "run_session.ps1"
$LlamaLog = Join-Path $DataDir "llama_server.log"
$LlamaErr = Join-Path $DataDir "llama_server.err.log"
$RuntimeLog = Join-Path $DataDir "runtime_live.log"
$RuntimeErr = Join-Path $DataDir "runtime_live.err.log"

$RunnerBody = @"
`$ErrorActionPreference = "Continue"
Set-Location "$RepoRoot"
`$env:QWEN_BASE_URL = "http://127.0.0.1:$QwenPort"
`$env:QWEN_MODEL = "$QwenModel"

`$dotEnv = Join-Path "$RepoRoot" ".env"
if (Test-Path `$dotEnv) {
    Get-Content `$dotEnv | ForEach-Object {
        if (`$_ -match '^\s*([^#=\s]+)\s*=\s*(.*)\s*$') {
            `$k = `$Matches[1]
            `$v = `$Matches[2].Trim().Trim('"').Trim("'")
            if (`$v) { [Environment]::SetEnvironmentVariable(`$k, `$v, "Process") }
        }
    }
}

Start-Process -FilePath "$LlamaBin" ``
    -ArgumentList @("-hf", "$HfRepo", "--jinja", "-ngl", "$Ngl", "-c", "$CtxSize", "--host", "127.0.0.1", "--port", "$QwenPort") ``
    -WorkingDirectory "$RepoRoot" ``
    -WindowStyle Hidden ``
    -RedirectStandardOutput "$LlamaLog" ``
    -RedirectStandardError "$LlamaErr"

for (`$i = 0; `$i -lt 120; `$i++) {
    try {
        `$r = Invoke-WebRequest -Uri "http://127.0.0.1:$QwenPort/health" -UseBasicParsing -TimeoutSec 2
        if (`$r.StatusCode -eq 200) { break }
    } catch {
        Start-Sleep -Seconds 1
    }
}

Start-Process -FilePath "$PythonExe" ``
    -ArgumentList @("-m", "runtime.live", "--host", "127.0.0.1", "--port", "$Port") ``
    -WorkingDirectory "$RepoRoot" ``
    -WindowStyle Hidden ``
    -RedirectStandardOutput "$RuntimeLog" ``
    -RedirectStandardError "$RuntimeErr"
"@

Set-Content -Path $RunnerScript -Value $RunnerBody -Encoding UTF8

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$RunnerScript`"" `
    -WorkingDirectory $RepoRoot

$CurrentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$Principal = New-ScheduledTaskPrincipal `
    -UserId $CurrentUser `
    -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Principal $Principal `
    -Description "Launch neuro-os llama-server and live sensory runtime in the active desktop session." `
    -Force | Out-Null

Start-ScheduledTask -TaskName $TaskName

Write-Host "Launched interactive session task '$TaskName'. Waiting for http://127.0.0.1:$Port/health ..."
for ($i = 0; $i -lt 120; $i++) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            Write-Host "Runtime ready on port $Port."
            $resp.Content
            exit 0
        }
    }
    catch {
        Start-Sleep -Seconds 1
    }
}

throw "Timed out waiting for http://127.0.0.1:$Port/health"
