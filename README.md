# neuro-os

A dual-half architecture separating the low-level GPU power/VRAM governor from the live sensory & LLM runtime.

## Repository Layout

```text
neuro-os/
├── kernel/                       # Rust: Loader-free GPU VMM & 30W governor
│   ├── Cargo.toml                # cudarc, nvml-wrapper, tokio, tracing
│   └── src/
│       ├── main.rs               # Event loop & CLI (--tdp-cap 30)
│       ├── vmm_pool.rs           # CUDA VMM virtual reserve / physical map & unmap
│       ├── slot.rs               # Synthetic "micro-LLM" struct (tensor handle + salience)
│       ├── telemetry.rs          # 20ms NVML power/VRAM/PCIe polling daemon
│       └── governor.rs           # Expand-until-limit loop + subtractive decay/eviction
├── runtime/                      # Python (FastAPI/asyncio): Live sensory & LLM bus
│   ├── app.py                    # FastAPI server & lifecycle wiring
│   ├── config.py                 # Environment-backed RuntimeConfig
│   ├── sensory/
│   │   ├── ears.py               # Silero VAD -> local Whisper/STT
│   │   ├── eyes.py               # OpenCV frame-diff delta sampler (no raw 30fps stream)
│   │   └── mouth.py              # Streaming TTS with VAD barge-in interrupt
│   ├── core/
│   │   ├── qwen_client.py        # llama-server client (reasoning_effort toggle + vision)
│   │   ├── claude_bridge.py      # Async escalation for deep creation + nightly sleep job
│   │   └── router.py             # Salience tagger & Gear 1 (Qwen) vs Gear 2 (Claude) switch
│   └── memory/
│       ├── schema.sql            # SQLite tables (facts, episodes, salience, last_accessed)
│       ├── vector_store.py       # Lightweight local vector index (sqlite-vec / BLOB fallback)
│       └── decay_daemon.py       # Background subtractive weakening & LRU eviction
├── scripts/
│   ├── start_qwen.sh             # Reproducible llama-server launch script (Linux/macOS)
│   ├── start_qwen.ps1            # Windows PowerShell llama-server launch script
│   └── nightly_sleep.py          # Nightly Claude memory consolidation & error review
└── tests/                        # Unit & integration tests for runtime + memory decay
```

## Phased Build Plan & Quickstart

### Milestone 1 — Loader-Free GPU Governor (`kernel/`)
Requires the Rust toolchain (`rustup` / `cargo`) and CUDA 12.8 drivers/toolkit (or `--simulate` / `--no-default-features` for hardware-free simulation):

```powershell
cd kernel
# Hardware CUDA 12.8 + NVML mode:
cargo run -- --tdp-cap 30 --hard-ceiling 28.5
# Pure software closed-loop simulation (no GPU required):
cargo run --no-default-features -- --tdp-cap 30 --simulate --max-ticks 200
cargo test --no-default-features
```

### Milestone 2 — Deterministic Memory & Decay (`runtime/memory/`)
```powershell
pytest tests/test_memory_decay.py -v
```

### Milestone 3 — Live Reflex Loop (`runtime/sensory/` + `qwen_client.py`)
1. Launch `llama-server` with Qwen4-35B-A3B and its vision projector:
   ```powershell
   .\scripts\start_qwen.ps1
   ```
   (Or `./scripts/start_qwen.sh` on Linux/macOS.)
2. Start the FastAPI runtime (API mode) or the live default-device sensory loop (default mic, camera, and OS speakers with low-FPS idle polling):
   ```powershell
   uvicorn runtime.app:create_app --factory --host 127.0.0.1 --port 8000
   # Or run the live sensory loop (requires optional `.[sensory]` dependencies):
   python -m runtime.live
   ```
   *(On Windows, launch `python -m runtime.live` from an interactive desktop session so OS privacy permissions allow default microphone, camera, and audio playback.)*

### Milestone 4 — Claude Escalation & Sleep Cycle (`claude_bridge.py`)
Set `ANTHROPIC_API_KEY` in `.env`, then run the nightly consolidation job:
```powershell
python scripts/nightly_sleep.py --db data/neuro_os.db --lookback-hours 24
```

Run the full Python test suite:
```powershell
pytest -v
```

## Remote Execution (SSH)

To deploy and run on a remote Windows machine (via an SSH host alias `<remote-host>` and target directory `C:\path\to\LLMOS`):

1. Sync the repository (or set `REMOTE_HOST` and `REMOTE_PATH` in `.env`):
   ```powershell
   .\scripts\sync_remote.ps1 -RemoteHost <remote-host> -RemotePath C:\path\to\LLMOS
   ```
2. Create an isolated venv on the remote host and install dependencies:
   ```powershell
   ssh <remote-host> "cd /d C:\path\to\LLMOS && python -m venv .venv && .venv\Scripts\python.exe -m pip install -e .[dev]"
   ```
3. Run the Python test suite remotely:
   ```powershell
   ssh <remote-host> "cd /d C:\path\to\LLMOS && .venv\Scripts\python.exe -m pytest -v"
   ```

### Hardware Notes (4 GiB Mobile GPUs)
- **Zero-Toolkit CUDA Driver PTX**: `kernel/` embeds an FP16 PTX module (`fp16_burn`) loaded directly via `nvcuda.dll` (`cuModuleLoadData` + `cuLaunchKernel`), so no CUDA Toolkit or `cublas64_12.dll` installation is required at runtime (only Rust/`cargo` to compile Milestone 1).
- **Qwen4-35B-A3B VRAM sizing**: `Qwen4-35B-A3B-Q4_K_M.gguf` exceeds 4 GiB VRAM, so on 4 GiB GPUs either reduce GPU offload layers (`$env:QWEN_NGL=8` or `0` for CPU offload) or point `QWEN_MODEL_PATH` to a smaller Q4 model that fits inside 4 GiB.

## Live Telemetry & Remote Dashboard

To give the remote laptop full access to its open desktop's default microphone, camera, and speakers while controlling and monitoring it from your main PC:

1. Start the interactive desktop session on the remote host (runs `llama-server` and `python -m runtime.live` inside the logged-in desktop session):
   ```powershell
   ssh <remote-host> "powershell -NoProfile -ExecutionPolicy Bypass -File C:\path\to\LLMOS\scripts\launch_interactive_session.ps1"
   ```
2. Open the SSH tunnel from your main PC:
   ```powershell
   .\scripts\connect_dashboard.ps1 -RemoteHost <remote-host>
   ```
3. Open `http://127.0.0.1:8000` in your browser for live 1 Hz GPU power/VRAM telemetry, live event stream, webcam delta snapshots, mic/camera/speaker toggles, VAD barge-in stop button, interactive Gear 1 / Gear 2 prompt console, and SQLite memory inspection.
4. To stop the remote session:
   ```powershell
   ssh <remote-host> "powershell -NoProfile -ExecutionPolicy Bypass -File C:\path\to\LLMOS\scripts\launch_interactive_session.ps1 -Stop"
   ```

## Self-Rewriting & Repo Cross-Sync

`neuro-os` supports Claude-driven, test-gated self-modification (`runtime/core/self_modify.py`) and GitHub-backed cross-sync (`runtime/core/repo_sync.py`):
- **Safety Gates:** Edits are restricted to `runtime/`, `scripts/`, `tests/`, and `kernel/src/`, pre-scanned for API keys/tokens/local paths before touching disk, and verified by `pytest` (plus `cargo test` when `kernel/` is edited) with automatic rollback on failure.
- **Branch Isolation:** By default, verified self-rewrites commit and push to `self/YYYYMMDD-HHMMSS` branches on GitHub rather than overwriting `main` unchecked.
- **PC Sync Helper:** Run `.\scripts\cross_sync.ps1` on your main PC to fast-forward `main` and list any `origin/self/*` branches created by the remote node.
