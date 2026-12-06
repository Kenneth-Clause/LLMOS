$ErrorActionPreference = "Stop"

$LlamaServerBin = if ($env:LLAMA_SERVER_BIN) { $env:LLAMA_SERVER_BIN } else { ".\build\bin\llama-server.exe" }
$ModelPath = if ($env:QWEN_MODEL_PATH) { $env:QWEN_MODEL_PATH } else { "Qwen4-35B-A3B-Q4_K_M.gguf" }
$MmprojPath = if ($env:QWEN_MMPROJ_PATH) { $env:QWEN_MMPROJ_PATH } else { "mmproj-Qwen4-35B-A3B-F16.gguf" }
$HostAddr = if ($env:QWEN_HOST) { $env:QWEN_HOST } else { "127.0.0.1" }
$Port = if ($env:QWEN_PORT) { $env:QWEN_PORT } else { "8080" }
$CtxSize = if ($env:QWEN_CTX_SIZE) { $env:QWEN_CTX_SIZE } else { "32768" }
$Ngl = if ($env:QWEN_NGL) { $env:QWEN_NGL } else { "99" }

& $LlamaServerBin `
  -m $ModelPath `
  --mmproj $MmprojPath `
  --jinja -ngl $Ngl -c $CtxSize `
  --host $HostAddr --port $Port
