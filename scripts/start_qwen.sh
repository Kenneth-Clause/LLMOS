#!/usr/bin/env bash
set -euo pipefail

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-./build/bin/llama-server}"
QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-Qwen4-35B-A3B-Q4_K_M.gguf}"
QWEN_MMPROJ_PATH="${QWEN_MMPROJ_PATH:-mmproj-Qwen4-35B-A3B-F16.gguf}"
HOST="${QWEN_HOST:-127.0.0.1}"
PORT="${QWEN_PORT:-8080}"
CTX_SIZE="${QWEN_CTX_SIZE:-32768}"
NGL="${QWEN_NGL:-99}"

exec "${LLAMA_SERVER_BIN}" \
  -m "${QWEN_MODEL_PATH}" \
  --mmproj "${QWEN_MMPROJ_PATH}" \
  --jinja -ngl "${NGL}" -c "${CTX_SIZE}" \
  --host "${HOST}" --port "${PORT}"
