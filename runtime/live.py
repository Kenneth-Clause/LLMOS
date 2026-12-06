from __future__ import annotations

import argparse
import asyncio
import logging
import time

import uvicorn

from runtime.app import create_app
from runtime.config import RuntimeConfig
from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.core.qwen_client import QwenClient, QwenConfig
from runtime.core.router import RouterOutcome, SalienceRouter
from runtime.memory.decay_daemon import DecayConfig, DecayDaemon
from runtime.memory.vector_store import MemoryStore
from runtime.sensory.ears import EarsConfig, EarsSensor, TranscriptEvent
from runtime.sensory.eyes import EyesConfig, EyesSensor
from runtime.sensory.mouth import MouthActuator, TtsSink, make_system_tts_sink

logger = logging.getLogger(__name__)


class LiveRuntime:
    """Event-driven sensory loop wiring default mic, camera, speakers, and LLM router."""

    def __init__(
        self,
        config: RuntimeConfig | None = None,
        *,
        camera_index: int = 0,
        poll_fps: float = 2.0,
        dry_tts: bool = False,
        tts_sink: TtsSink | None = None,
        qwen_client: QwenClient | None = None,
        claude_bridge: ClaudeBridge | None = None,
        frame_freshness_sec: float = 30.0,
    ) -> None:
        self.config = config or RuntimeConfig.from_env()
        self.frame_freshness_sec = frame_freshness_sec

        self.store = MemoryStore(self.config.memory_db_path)
        self.decay = DecayDaemon(
            self.store,
            DecayConfig(
                interval_sec=self.config.decay_interval_sec,
                decay_rate=self.config.decay_rate,
                purge_threshold=self.config.purge_threshold,
            ),
        )
        self.qwen = qwen_client or QwenClient(
            QwenConfig(base_url=self.config.qwen_base_url, model=self.config.qwen_model)
        )
        self.claude = claude_bridge or ClaudeBridge(
            ClaudeConfig(
                api_key=self.config.anthropic_api_key,
                model=self.config.claude_model,
            )
        )

        self.barge_in_event = asyncio.Event()
        resolved_sink = tts_sink if tts_sink is not None else (None if dry_tts else make_system_tts_sink())
        self.mouth = MouthActuator(
            barge_in_event=self.barge_in_event,
            tts_sink=resolved_sink,
        )
        self.eyes = EyesSensor(
            EyesConfig(
                camera_index=camera_index,
                poll_fps=poll_fps,
                min_delta_ratio=0.05,
                min_emit_interval_sec=1.5,
            )
        )
        self.ears = EarsSensor(
            EarsConfig(),
            barge_in_event=self.barge_in_event,
        )
        self.router = SalienceRouter(
            memory_store=self.store,
            qwen_client=self.qwen,
            claude_bridge=self.claude,
            mouth=self.mouth,
        )

    def _fresh_frame_jpeg(self) -> bytes | None:
        frame = self.eyes.latest_frame
        if frame is None:
            return None
        if (time.time() - frame.timestamp) <= self.frame_freshness_sec:
            return frame.jpeg_bytes
        return None

    async def handle_transcript(self, event: TranscriptEvent) -> RouterOutcome:
        """Routes a transcribed utterance with the freshest visual delta frame."""
        frame_jpeg = self._fresh_frame_jpeg()
        return await self.router.handle_input(
            event.text,
            source="ears",
            frame_jpeg=frame_jpeg,
            speak=True,
            await_escalation=True,
        )

    async def _transcript_consumer(self) -> None:
        while True:
            event = await self.ears.queue.get()
            try:
                outcome = await self.handle_transcript(event)
                logger.info(
                    "handled transcript gear=%s salience=%.2f",
                    int(outcome.decision.gear),
                    outcome.decision.salience,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("failed handling transcript")

    async def run(self, *, enable_mic: bool = True, enable_camera: bool = True) -> None:
        await self.decay.start()
        tasks: list[asyncio.Task[None]] = [
            asyncio.create_task(self._transcript_consumer(), name="transcript-consumer")
        ]
        if enable_camera:
            tasks.append(asyncio.create_task(self.eyes.run_camera(), name="eyes-camera"))
        if enable_mic:
            tasks.append(asyncio.create_task(self.ears.run_microphone(), name="ears-microphone"))

        try:
            await asyncio.gather(*tasks)
        finally:
            self.ears.stop()
            self.eyes.stop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.close()

    async def close(self) -> None:
        await self.decay.stop()
        await self.qwen.close()
        await self.claude.close()
        self.store.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the live neuro-os sensory loop + telemetry dashboard."
    )
    parser.add_argument("--no-mic", action="store_true", help="Disable live microphone input.")
    parser.add_argument("--no-camera", action="store_true", help="Disable live camera polling.")
    parser.add_argument("--dry-tts", action="store_true", help="Disable OS audio output.")
    parser.add_argument("--no-server", action="store_true", help="Run headless without FastAPI/WebSocket dashboard.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Dashboard bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Dashboard bind port.")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--poll-fps", type=float, default=2.0, help="Idle camera delta poll FPS.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()

    if args.no_server:
        runtime = LiveRuntime(
            camera_index=args.camera_index,
            poll_fps=args.poll_fps,
            dry_tts=args.dry_tts,
        )
        asyncio.run(runtime.run(enable_mic=not args.no_mic, enable_camera=not args.no_camera))
        return

    app = create_app(
        RuntimeConfig.from_env(),
        enable_sensory=not (args.no_mic and args.no_camera),
        dry_tts=args.dry_tts,
        camera_index=args.camera_index,
        poll_fps=args.poll_fps,
    )
    app.state.sensory_state["mic_enabled"] = not args.no_mic
    app.state.sensory_state["camera_enabled"] = not args.no_camera
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
