from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import re
from typing import AsyncIterable, Awaitable, Callable

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\n])\s+")


@dataclass(slots=True)
class MouthConfig:
    min_chunk_chars: int = 24
    interrupt_poll_sec: float = 0.02


@dataclass(slots=True)
class SpeakResult:
    spoken_chunks: list[str] = field(default_factory=list)
    interrupted: bool = False


TtsSink = Callable[[str], Awaitable[None]]


async def _noop_sink(chunk: str) -> None:
    await asyncio.sleep(0)


class MouthActuator:
    """Streaming TTS actuator that halts immediately on VAD barge-in interrupt."""

    def __init__(
        self,
        config: MouthConfig | None = None,
        *,
        barge_in_event: asyncio.Event | None = None,
        tts_sink: TtsSink | None = None,
    ) -> None:
        self.config = config or MouthConfig()
        self.barge_in_event = barge_in_event or asyncio.Event()
        self._sink: TtsSink = tts_sink or _noop_sink
        self._is_speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def interrupt(self) -> None:
        """Immediately aborts any active utterance."""
        self.barge_in_event.set()

    def clear_interrupt(self) -> None:
        self.barge_in_event.clear()

    async def speak_text(self, text: str) -> SpeakResult:
        chunks = [c.strip() for c in _SENTENCE_SPLIT_RE.split(text.strip()) if c.strip()]

        async def _iter() -> AsyncIterable[str]:
            for chunk in chunks:
                yield chunk

        return await self.speak_stream(_iter())

    async def speak_stream(self, token_stream: AsyncIterable[str]) -> SpeakResult:
        """Buffers incoming tokens into speakable clauses and aborts instantly on barge-in."""
        result = SpeakResult()
        self.barge_in_event.clear()
        self._is_speaking = True
        buffer: list[str] = []

        try:
            async for token in token_stream:
                if self.barge_in_event.is_set():
                    result.interrupted = True
                    return result

                buffer.append(token)
                joined = "".join(buffer)
                if len(joined) >= self.config.min_chunk_chars or joined.endswith((".", "!", "?", "\n")):
                    chunk = joined.strip()
                    buffer.clear()
                    if chunk:
                        interrupted = await self._emit_with_barge_in(chunk, result)
                        if interrupted:
                            return result

            tail = "".join(buffer).strip()
            if tail and not self.barge_in_event.is_set():
                await self._emit_with_barge_in(tail, result)
            elif self.barge_in_event.is_set():
                result.interrupted = True
        finally:
            self._is_speaking = False

        return result

    async def _emit_with_barge_in(self, chunk: str, result: SpeakResult) -> bool:
        if self.barge_in_event.is_set():
            result.interrupted = True
            return True

        sink_task = asyncio.create_task(self._sink(chunk))
        barge_task = asyncio.create_task(self.barge_in_event.wait())
        done, pending = await asyncio.wait(
            {sink_task, barge_task},
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in pending:
            task.cancel()
        for task in pending:
            try:
                await task
            except asyncio.CancelledError:
                pass

        if barge_task in done and self.barge_in_event.is_set():
            logger.info("TTS interrupted by VAD barge-in")
            result.interrupted = True
            return True

        # Propagate sink exceptions if any occurred.
        await sink_task
        result.spoken_chunks.append(chunk)
        return False
