from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import sys
import time
from typing import Awaitable, Callable

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VisualDeltaEvent:
    delta_ratio: float
    jpeg_bytes: bytes
    timestamp: float = field(default_factory=time.time)
    width: int = 0
    height: int = 0


@dataclass(slots=True)
class FrameVerdict:
    ok: bool
    reason: str
    metrics: dict[str, float]


@dataclass(slots=True)
class EyesConfig:
    camera_index: int = 0
    poll_fps: float = 5.0
    pixel_diff_threshold: int = 25
    min_delta_ratio: float = 0.04
    min_emit_interval_sec: float = 1.0
    jpeg_quality: int = 80


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel() - float(a.mean())
    bf = b.ravel() - float(b.mean())
    denom = float(np.sqrt((af * af).sum() * (bf * bf).sum()))
    return float((af * bf).sum() / denom) if denom > 0.0 else 1.0


def check_frame_integrity(frame_bgr: np.ndarray) -> FrameVerdict:
    """Rejects corrupted/static/torn camera buffers before they reach a vision LLM."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3 or frame_bgr.shape[0] < 4 or frame_bgr.shape[1] < 4:
        return FrameVerdict(False, "invalid_shape", {})

    gray = frame_bgr[..., :3].astype(np.float32).mean(axis=2)
    if float(gray.std()) < 1.5:
        return FrameVerdict(True, "uniform_dark", {"std": float(gray.std())})

    h_corr = _corr(gray[:, :-1], gray[:, 1:])
    v_corr = _corr(gray[:-1, :], gray[1:, :])
    rgb_corr = float(
        np.mean(
            [
                _corr(frame_bgr[..., i].astype(np.float32), frame_bgr[..., j].astype(np.float32))
                for i, j in ((0, 1), (1, 2), (0, 2))
            ]
        )
    )
    row_mean = gray.mean(axis=1)
    black_rows = float((row_mean < 3.0).mean())
    row_jump = float(np.abs(np.diff(row_mean)).max()) if len(row_mean) > 1 else 0.0
    metrics = {
        "h_corr": round(h_corr, 4),
        "v_corr": round(v_corr, 4),
        "rgb_corr": round(rgb_corr, 4),
        "black_rows": round(black_rows, 4),
        "row_jump": round(row_jump, 2),
    }

    if v_corr < 0.5 and h_corr < 0.5:
        return FrameVerdict(False, "noise_like: neighbor pixels uncorrelated", metrics)
    if rgb_corr < 0.25 and float(frame_bgr[..., :3].std()) > 5.0:
        return FrameVerdict(False, "channels_uncorrelated: likely corrupt buffer", metrics)
    if black_rows > 0.02 and row_jump > 60.0 and v_corr < 0.7:
        return FrameVerdict(False, "scanline_tear: black strip + abrupt row jump", metrics)

    return FrameVerdict(True, "ok", metrics)


def open_camera_capture(camera_index: int):
    """Opens camera using DirectShow first on Windows (avoids MSMF static buffers)."""
    import cv2  # type: ignore

    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(camera_index)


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
        """Captures frames at low polling FPS, dropping corrupt frames and auto-reopening."""
        import cv2  # type: ignore

        cap = await asyncio.to_thread(open_camera_capture, self.config.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"failed to open camera index {self.config.camera_index}")

        self._running = True
        sleep_sec = 1.0 / max(0.5, self.config.poll_fps)
        corrupt_streak = 0
        try:
            while self._running:
                ok, frame = await asyncio.to_thread(cap.read)
                if not ok or frame is None:
                    corrupt_streak += 1
                else:
                    verdict = check_frame_integrity(frame)
                    if not verdict.ok:
                        corrupt_streak += 1
                        logger.warning("dropped corrupt camera frame (%s)", verdict.reason)
                    else:
                        corrupt_streak = 0
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        ok_enc, buf = cv2.imencode(
                            ".jpg",
                            frame,
                            [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality],
                        )
                        if ok_enc:
                            await self.process_frame(gray, buf.tobytes())

                if corrupt_streak >= 5:
                    logger.warning("camera returned %d bad frames; reopening capture", corrupt_streak)
                    corrupt_streak = 0
                    self._prev_gray = None
                    await asyncio.to_thread(cap.release)
                    await asyncio.sleep(1.0)
                    cap = await asyncio.to_thread(open_camera_capture, self.config.camera_index)

                await asyncio.sleep(sleep_sec)
        finally:
            await asyncio.to_thread(cap.release)

    def stop(self) -> None:
        self._running = False
