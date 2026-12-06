from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Awaitable, Callable

import numpy as np


@dataclass(slots=True)
class VisualDeltaEvent:
    delta_ratio: float
    jpeg_bytes: bytes
    timestamp: float = field(default_factory=time.time)
    width: int = 0
    height: int = 0


@dataclass(slots=True)
class EyesConfig:
    camera_index: int = 0
    poll_fps: float = 5.0
    pixel_diff_threshold: int = 25
    min_delta_ratio: float = 0.04
    min_emit_interval_sec: float = 1.0
    jpeg_quality: int = 80


def compute_frame_delta_ratio(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pixel_threshold: int = 25,
) -> float:
    """Computes fraction of pixels whose absolute intensity difference exceeds threshold."""
    if prev_gray.shape != curr_gray.shape:
        raise ValueError(f"frame shape mismatch: {prev_gray.shape} != {curr_gray.shape}")
    if prev_gray.size == 0:
        return 0.0
    diff = np.abs(curr_gray.astype(np.int16) - prev_gray.astype(np.int16))
    changed = int(np.count_nonzero(diff >= pixel_threshold))
    return changed / float(prev_gray.size)


class EyesSensor:
    """OpenCV frame-diff delta sampler (avoids streaming raw 30fps video to LLMs)."""

    def __init__(
        self,
        config: EyesConfig | None = None,
        *,
        on_delta: Callable[[VisualDeltaEvent], Awaitable[None]] | None = None,
    ) -> None:
        self.config = config or EyesConfig()
        self.on_delta = on_delta
        self.queue: asyncio.Queue[VisualDeltaEvent] = asyncio.Queue()
        self._prev_gray: np.ndarray | None = None
        self._last_emit_ts: float = 0.0
        self._latest_frame: VisualDeltaEvent | None = None
        self._running = False

    @property
    def latest_frame(self) -> VisualDeltaEvent | None:
        return self._latest_frame

    async def process_frame(
        self,
        gray_frame: np.ndarray,
        jpeg_bytes: bytes,
        *,
        timestamp: float | None = None,
    ) -> VisualDeltaEvent | None:
        """Evaluates a grayscale frame against the previous frame and emits only on delta."""
        ts = timestamp if timestamp is not None else time.time()

        if self._prev_gray is None:
            self._prev_gray = gray_frame
            return None

        ratio = compute_frame_delta_ratio(
            self._prev_gray,
            gray_frame,
            pixel_threshold=self.config.pixel_diff_threshold,
        )
        if ratio < self.config.min_delta_ratio:
            return None

        if (ts - self._last_emit_ts) < self.config.min_emit_interval_sec:
            return None

        self._prev_gray = gray_frame
        self._last_emit_ts = ts
        h, w = gray_frame.shape[:2]
        event = VisualDeltaEvent(
            delta_ratio=ratio,
            jpeg_bytes=jpeg_bytes,
            timestamp=ts,
            width=int(w),
            height=int(h),
        )
        self._latest_frame = event
        await self.queue.put(event)
        if self.on_delta is not None:
            await self.on_delta(event)
        return event

    async def run_camera(self) -> None:
        """Captures frames at low polling FPS and emits only significant visual deltas."""
        import cv2  # type: ignore

        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"failed to open camera index {self.config.camera_index}")

        self._running = True
        sleep_sec = 1.0 / max(0.5, self.config.poll_fps)
        try:
            while self._running:
                ok, frame = await asyncio.to_thread(cap.read)
                if not ok:
                    await asyncio.sleep(sleep_sec)
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ok_enc, buf = cv2.imencode(
                    ".jpg",
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality],
                )
                if ok_enc:
                    await self.process_frame(gray, buf.tobytes())
                await asyncio.sleep(sleep_sec)
        finally:
            cap.release()

    def stop(self) -> None:
        self._running = False
