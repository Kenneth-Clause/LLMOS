from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import asdict, dataclass, field
import logging
import shutil
import time
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GpuTelemetry:
    available: bool = False
    gpu_name: str = "unavailable"
    power_watts: float = 0.0
    temp_c: int = 0
    gpu_util_pct: int = 0
    vram_used_mb: int = 0
    vram_total_mb: int = 0
    vram_pct: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_audio_devices() -> dict[str, Any]:
    """Safely inspects default input/output audio devices via sounddevice."""
    try:
        import sounddevice as sd  # type: ignore

        devices = sd.query_devices()
        default_in, default_out = sd.default.device
        in_name = None
        out_name = None
        if default_in is not None and 0 <= int(default_in) < len(devices):
            in_name = str(devices[int(default_in)]["name"])
        if default_out is not None and 0 <= int(default_out) < len(devices):
            out_name = str(devices[int(default_out)]["name"])
        return {
            "available": True,
            "device_count": len(devices),
            "default_input": int(default_in) if default_in is not None else None,
            "default_input_name": in_name,
            "default_output": int(default_out) if default_out is not None else None,
            "default_output_name": out_name,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


async def query_nvidia_smi() -> GpuTelemetry:
    """Queries live GPU power, temperature, utilization, and VRAM via nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return GpuTelemetry(available=False)

    proc = await asyncio.create_subprocess_exec(
        exe,
        "--query-gpu=name,power.draw,temperature.gpu,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return GpuTelemetry(available=False)

    if proc.returncode != 0:
        return GpuTelemetry(available=False)

    line = stdout.decode("utf-8", errors="replace").strip().splitlines()[0] if stdout else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 6:
        return GpuTelemetry(available=False)

    def _f(val: str) -> float:
        try:
            return float(val)
        except ValueError:
            return 0.0

    def _i(val: str) -> int:
        try:
            return int(float(val))
        except ValueError:
            return 0

    vram_used = _i(parts[4])
    vram_total = _i(parts[5])
    vram_pct = round((vram_used / vram_total) * 100.0, 1) if vram_total > 0 else 0.0
    return GpuTelemetry(
        available=True,
        gpu_name=parts[0],
        power_watts=round(_f(parts[1]), 2),
        temp_c=_i(parts[2]),
        gpu_util_pct=_i(parts[3]),
        vram_used_mb=vram_used,
        vram_total_mb=vram_total,
        vram_pct=vram_pct,
        timestamp=time.time(),
    )


class TelemetryHub:
    """Maintains rolling GPU telemetry, event stream, and WebSocket subscribers."""

    def __init__(self, *, poll_interval_sec: float = 1.0) -> None:
        self.poll_interval_sec = max(0.25, poll_interval_sec)
        self.latest_gpu = GpuTelemetry()
        self.gpu_history: deque[dict[str, Any]] = deque(maxlen=120)
        self.events: deque[dict[str, Any]] = deque(maxlen=200)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._audio_cache: dict[str, Any] | None = None

    def audio_info(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._audio_cache is None or refresh:
            self._audio_cache = probe_audio_devices()
        return self._audio_cache

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def _broadcast(self, payload: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def emit(self, kind: str, message: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        entry = {
            "type": "event",
            "kind": kind,
            "message": message,
            "data": data or {},
            "timestamp": time.time(),
        }
        self.events.append(entry)
        self._broadcast(entry)
        return entry

    def snapshot(
        self,
        *,
        memory_stats: dict[str, Any] | None = None,
        sensory_state: dict[str, Any] | None = None,
        qwen_healthy: bool | None = None,
    ) -> dict[str, Any]:
        return {
            "type": "snapshot",
            "gpu": self.latest_gpu.to_dict(),
            "gpu_history": list(self.gpu_history),
            "events": list(self.events)[-50:],
            "audio": self.audio_info(),
            "memory": memory_stats or {},
            "sensory": sensory_state or {},
            "qwen_healthy": qwen_healthy,
            "timestamp": time.time(),
        }

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._poll_loop(), name="gpu-telemetry-poller")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                gpu = await query_nvidia_smi()
                self.latest_gpu = gpu
                gpu_dict = gpu.to_dict()
                if gpu.available:
                    self.gpu_history.append(
                        {
                            "t": gpu.timestamp,
                            "w": gpu.power_watts,
                            "v": gpu.vram_pct,
                            "u": gpu.gpu_util_pct,
                        }
                    )
                self._broadcast({"type": "gpu", "gpu": gpu_dict})
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("GPU telemetry poll failed")

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_sec)
            except asyncio.TimeoutError:
                continue
