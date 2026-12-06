from __future__ import annotations

import asyncio

import numpy as np

from runtime.sensory.ears import EarsSensor
from runtime.sensory.eyes import EyesConfig, EyesSensor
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
