from __future__ import annotations

import asyncio
import json
import os
import time

import numpy as np

from runtime.core.qwen_client import QwenClient, QwenConfig
from runtime.sensory.ears import EarsSensor
from runtime.sensory.eyes import EyesConfig, EyesSensor
from runtime.sensory.mouth import MouthActuator, MouthConfig


def _probe_audio_devices() -> dict:
    try:
        import sounddevice as sd  # type: ignore

        devs = sd.query_devices()
        default_in, default_out = sd.default.device
        return {
            "available": True,
            "device_count": len(devs),
            "default_input": int(default_in) if default_in is not None else None,
            "default_output": int(default_out) if default_out is not None else None,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _capture_or_synth_frame() -> tuple[bytes, str]:
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_enc:
                    return buf.tobytes(), "webcam-0"
    except Exception:
        pass

    try:
        import cv2  # type: ignore

        img = np.zeros((128, 128, 3), dtype=np.uint8)
        img[32:96, 32:96] = (40, 180, 240)
        ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok_enc:
            return buf.tobytes(), "synthetic-jpeg"
    except Exception:
        pass
    return b"", "none"


async def _run() -> None:
    audio_info = _probe_audio_devices()
    jpeg_bytes, frame_source = _capture_or_synth_frame()

    # Verify delta sampler rejects static frames and emits on motion.
    eyes = EyesSensor(EyesConfig(min_delta_ratio=0.10, min_emit_interval_sec=0.0))
    gray0 = np.zeros((32, 32), dtype=np.uint8)
    gray1 = np.full((32, 32), 200, dtype=np.uint8)
    assert await eyes.process_frame(gray0, jpeg_bytes, timestamp=1.0) is None
    delta_ev = await eyes.process_frame(gray1, jpeg_bytes, timestamp=2.0)
    assert delta_ev is not None and delta_ev.delta_ratio == 1.0

    # Query live llama-server in Gear 1 reflex mode.
    base_url = os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8080")
    model = os.getenv("QWEN_MODEL", "Qwen3-VL-2B-Instruct")
    client = QwenClient(QwenConfig(base_url=base_url, model=model, timeout_sec=60.0))
    try:
        # Warm up both text and vision projector caches before measuring latency.
        _ = await client.chat(
            "Say OK.",
            enable_thinking=False,
            reasoning_effort="low",
            max_tokens=16,
        )
        if jpeg_bytes:
            _ = await client.chat(
                "One word: ready?",
                image_jpeg=jpeg_bytes,
                enable_thinking=False,
                reasoning_effort="low",
                max_tokens=16,
            )

        t_text = time.perf_counter()
        text_reply = await client.chat(
            "Reply in 5 words: systems online and ready.",
            enable_thinking=False,
            reasoning_effort="low",
            max_tokens=24,
        )
        text_reflex_ms = (time.perf_counter() - t_text) * 1000.0

        t_vis = time.perf_counter()
        vision_reply = await client.chat(
            "Describe what is in this frame in one short sentence.",
            image_jpeg=jpeg_bytes if jpeg_bytes else None,
            enable_thinking=False,
            reasoning_effort="low",
            max_tokens=48,
        )
        vision_reflex_ms = (time.perf_counter() - t_vis) * 1000.0
    finally:
        await client.close()

    # Verify VAD barge-in interrupts streaming TTS immediately.
    barge_in = asyncio.Event()
    ears = EarsSensor(barge_in_event=barge_in)
    cancelled = False

    async def slow_sink(_chunk: str) -> None:
        nonlocal cancelled
        try:
            await asyncio.sleep(2.0)
        except asyncio.CancelledError:
            cancelled = True
            raise

    mouth = MouthActuator(MouthConfig(min_chunk_chars=5), barge_in_event=barge_in, tts_sink=slow_sink)
    speak_task = asyncio.create_task(mouth.speak_text(vision_reply or "Hello world, testing barge in."))
    await asyncio.sleep(0.03)
    ears.trigger_barge_in()
    speak_res = await speak_task
    assert speak_res.interrupted and cancelled

    assert text_reflex_ms < 1500.0, f"text reflex {text_reflex_ms:.1f}ms exceeded 1500ms budget"
    assert vision_reflex_ms < 1500.0, f"vision reflex {vision_reflex_ms:.1f}ms exceeded 1500ms budget"

    print(
        json.dumps(
            {
                "milestone": 3,
                "status": "PASS",
                "audio": audio_info,
                "frame_source": frame_source,
                "frame_bytes": len(jpeg_bytes),
                "text_reflex_ms": round(text_reflex_ms, 2),
                "vision_reflex_ms": round(vision_reflex_ms, 2),
                "text_reply": text_reply.strip(),
                "vision_reply": vision_reply.strip(),
                "barge_in_interrupted": speak_res.interrupted,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(_run())
