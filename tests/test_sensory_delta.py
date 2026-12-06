from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time

import httpx
import numpy as np

from runtime.config import RuntimeConfig
from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.core.qwen_client import QwenClient, QwenConfig
from runtime.live import LiveRuntime
from runtime.sensory.ears import EarsSensor
from runtime.sensory.eyes import EyesConfig, EyesSensor, check_frame_integrity
from runtime.sensory.mouth import MouthActuator, MouthConfig


def test_eyes_delta_sampling_and_cooldown() -> None:
    async def _run() -> None:
        eyes = EyesSensor(
            EyesConfig(
                pixel_diff_threshold=20,
                min_delta_ratio=0.10,
                min_emit_interval_sec=1.0,
            )
        )
        base = np.zeros((32, 32), dtype=np.uint8)
        assert await eyes.process_frame(base, b"jpg0", timestamp=10.0) is None

        # Identical frame -> ignored.
        assert await eyes.process_frame(base.copy(), b"jpg1", timestamp=10.2) is None

        # Large change (>10% pixels) after cooldown -> emitted.
        moved = base.copy()
        moved[:16, :16] = 200  # 25% of pixels changed
        ev1 = await eyes.process_frame(moved, b"jpg2", timestamp=11.5)
        assert ev1 is not None
        assert ev1.delta_ratio >= 0.24
        assert eyes.latest_frame is ev1

        # Large change inside cooldown window -> suppressed.
        moved2 = moved.copy()
        moved2[16:, 16:] = 200
        assert await eyes.process_frame(moved2, b"jpg3", timestamp=12.0) is None

    asyncio.run(_run())


def test_mouth_vad_barge_in_interrupt() -> None:
    async def _run() -> None:
        barge_in = asyncio.Event()
        ears = EarsSensor(barge_in_event=barge_in)
        spoken: list[str] = []

        async def slow_tts_sink(chunk: str) -> None:
            spoken.append(chunk)
            await asyncio.sleep(0.08)

        mouth = MouthActuator(
            MouthConfig(min_chunk_chars=5),
            barge_in_event=barge_in,
            tts_sink=slow_tts_sink,
        )

        async def token_stream():
            for tok in ["Hello there. ", "This is a long sentence. ", "Never spoken."]:
                yield tok
                await asyncio.sleep(0.01)

        speak_task = asyncio.create_task(mouth.speak_stream(token_stream()))
        await asyncio.sleep(0.04)
        ears.trigger_barge_in()
        result = await speak_task

        assert result.interrupted is True
        assert len(result.spoken_chunks) == 0

    asyncio.run(_run())


def test_mouth_cancels_running_sink_immediately() -> None:
    async def _run() -> None:
        barge_in = asyncio.Event()
        cancelled = False

        async def cancellable_sink(_chunk: str) -> None:
            nonlocal cancelled
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled = True
                raise

        mouth = MouthActuator(
            MouthConfig(min_chunk_chars=5),
            barge_in_event=barge_in,
            tts_sink=cancellable_sink,
        )
        task = asyncio.create_task(mouth.speak_text("Hello world, keep talking for a while."))
        await asyncio.sleep(0.03)
        barge_in.set()
        result = await task

        assert result.interrupted is True
        assert cancelled is True

    asyncio.run(_run())


def test_live_runtime_wires_ears_eyes_router_and_mouth(tmp_path: Path) -> None:
    qwen_payloads: list[dict] = []
    spoken: list[str] = []

    def qwen_handler(request: httpx.Request) -> httpx.Response:
        qwen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "I see movement on camera."}}]},
        )

    async def recording_sink(chunk: str) -> None:
        spoken.append(chunk)

    async def _run() -> None:
        live = LiveRuntime(
            RuntimeConfig(memory_db_path=tmp_path / "live.db"),
            tts_sink=recording_sink,
            qwen_client=QwenClient(QwenConfig(), transport=httpx.MockTransport(qwen_handler)),
            claude_bridge=ClaudeBridge(
                ClaudeConfig(api_key="test-key"),
                transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"content": []})),
            ),
        )
        try:
            now = time.time()
            base = np.zeros((16, 16), dtype=np.uint8)
            moved = np.full((16, 16), 255, dtype=np.uint8)
            await live.eyes.process_frame(base, b"jpg0", timestamp=now - 5.0)
            delta = await live.eyes.process_frame(moved, b"\xff\xd8\xff\xe0cam", timestamp=now)
            assert delta is not None

            event = await live.ears.inject_transcript("What just moved?", barge_in=False)
            outcome = await live.handle_transcript(event)

            assert outcome.reflex_response == "I see movement on camera."
            assert spoken == ["I see movement on camera."]
            assert live.store.stats()["episodes"] == 1
        finally:
            await live.close()

    asyncio.run(_run())
    assert len(qwen_payloads) == 1
    user_content = qwen_payloads[0]["messages"][-1]["content"]
    assert isinstance(user_content, list)
    assert user_content[1]["type"] == "image_url"


def test_frame_integrity_rejects_rgb_static_and_accepts_smooth_scene() -> None:
    rng = np.random.default_rng(42)
    static = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    v_bad = check_frame_integrity(static)
    assert v_bad.ok is False
    assert "noise_like" in v_bad.reason

    # Smooth natural gradient
    grad_1d = np.linspace(20, 220, 64, dtype=np.uint8)
    smooth = np.repeat(grad_1d[None, :], 64, axis=0)
    smooth_bgr = np.stack([smooth, smooth, smooth], axis=2)
    assert check_frame_integrity(smooth_bgr).ok is True

    # Uniform dark frame (dark room)
    dark = np.zeros((64, 64, 3), dtype=np.uint8)
    v_dark = check_frame_integrity(dark)
    assert v_dark.ok is True
    assert v_dark.reason == "uniform_dark"

