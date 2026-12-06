param(
    [string]$HfRepo = "ggml-org/Qwen3-VL-2B-Instruct-GGUF",
    [int]$CtxSize = 8192,
    [int]$Ngl = 99,
    [int]$Port = 8080,
    [int]$WaitSec = 240
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LlamaBin = Join-Path $RepoRoot "bin\llama-server\llama-server.exe"
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VerifyScript = Join-Path $RepoRoot "scripts\verify_milestone3.py"

if (-not (Test-Path $LlamaBin)) {
    throw "llama-server.exe not found at $LlamaBin"
}

$env:QWEN_BASE_URL = "http://127.0.0.1:$Port"
$env:QWEN_MODEL = "Qwen3-VL-2B-Instruct"

$OutLog = Join-Path $env:TEMP "llama_m3.out.log"
$ErrLog = Join-Path $env:TEMP "llama_m3.err.log"
Remove-Item -Force -ErrorAction SilentlyContinue $OutLog, $ErrLog

Write-Host "Starting llama-server ($HfRepo, ngl=$Ngl, ctx=$CtxSize)..."
$proc = Start-Process -FilePath $LlamaBin `
    -ArgumentList @("-hf", $HfRepo, "--jinja", "-ngl", "$Ngl", "-c", "$CtxSize", "--host", "127.0.0.1", "--port", "$Port") `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrLog `
    -PassThru

try {
    $ready = $false
    for ($i = 0; $i -lt $WaitSec; $i++) {
        if ($proc.HasExited) {
            Write-Host "llama-server exited prematurely with code $($proc.ExitCode)"
            if (Test-Path $ErrLog) { Get-Content $ErrLog -Tail 40 }
            exit 1
        }
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        }
        catch {
            Start-Sleep -Seconds 1
        }
    }

    if (-not $ready) {
        Write-Host "Timed out waiting for llama-server /health after ${WaitSec}s"
        if (Test-Path $ErrLog) { Get-Content $ErrLog -Tail 40 }
        exit 1
    }

    Write-Host "--- GPU POWER IDLE WITH MODEL LOADED ---"
    nvidia-smi --query-gpu=power.draw,memory.used,memory.total --format=csv,noheader

    Write-Host "--- MILESTONE 3 VERIFY ---"
    & $PythonExe $VerifyScript
    $verifyCode = $LASTEXITCODE

    Write-Host "--- GPU POWER POST-INFERENCE ---"
    nvidia-smi --query-gpu=power.draw,memory.used,memory.total --format=csv,noheader

    exit $verifyCode
}
finally {
    if ($proc -and -not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        $proc.WaitForExit(5000) | Out-Null
    }
}
