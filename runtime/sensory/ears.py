from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import os
import time
from typing import Awaitable, Callable

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TranscriptEvent:
    text: str
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)
    duration_sec: float = 0.0


@dataclass(slots=True)
class EarsConfig:
    sample_rate: int = 16000
    chunk_samples: int = 512
    vad_threshold: float = 0.5
    silence_hangover_sec: float = 0.6
    whisper_model: str = "base.en"
    device: str = "cpu"
    compute_type: str = "int8"
    min_confidence: float = 0.45
    min_words: int = 2
    wake_words: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> EarsConfig:
        raw_wake = os.getenv("EARS_WAKE_WORDS", "").strip()
        words = tuple(w.strip().lower() for w in raw_wake.split(",") if w.strip())
        return cls(wake_words=words)


class EarsSensor:
    """Silero VAD -> local Whisper/STT sensor with instant VAD barge-in signaling."""

    def __init__(
        self,
        config: EarsConfig | None = None,
        *,
        barge_in_event: asyncio.Event | None = None,
        on_speech_start: Callable[[], None] | None = None,
        on_transcript: Callable[[TranscriptEvent], Awaitable[None]] | None = None,
    ) -> None:
        self.config = config or EarsConfig()
        self.barge_in_event = barge_in_event or asyncio.Event()
        self.on_speech_start = on_speech_start
        self.on_transcript = on_transcript
        self.queue: asyncio.Queue[TranscriptEvent] = asyncio.Queue()
        self._running = False
        self._vad_model = None
        self._whisper_model = None

    def trigger_barge_in(self) -> None:
        """Signals active speech onset so mouth playback stops immediately."""
        self.barge_in_event.set()
        if self.on_speech_start is not None:
            self.on_speech_start()

    def clear_barge_in(self) -> None:
        self.barge_in_event.clear()

    async def inject_transcript(
        self,
        text: str,
        *,
        confidence: float = 1.0,
        duration_sec: float = 0.0,
        barge_in: bool = True,
    ) -> TranscriptEvent:
        """Injects a transcript event without requiring live microphone hardware."""
        if barge_in:
            self.trigger_barge_in()
        event = TranscriptEvent(
            text=text.strip(),
            confidence=confidence,
            duration_sec=duration_sec,
        )
        await self.queue.put(event)
        if self.on_transcript is not None:
            await self.on_transcript(event)
        return event

    def _load_models(self) -> None:
        if self._vad_model is None:
            import torch  # type: ignore

            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                trust_repo=True,
            )
            self._vad_model = model

        if self._whisper_model is None:
            from faster_whisper import WhisperModel  # type: ignore

            self._whisper_model = WhisperModel(
                self.config.whisper_model,
                device=self.config.device,
                compute_type=self.config.compute_type,
            )

    def _transcribe_audio(self, audio_f32: np.ndarray) -> tuple[str, float]:
        segments, _ = self._whisper_model.transcribe(audio_f32, beam_size=1, vad_filter=False)
        texts: list[str] = []
        probs: list[float] = []
        for seg in segments:
            t = seg.text.strip()
            if t:
                texts.append(t)
                probs.append(float(getattr(seg, "avg_logprob", -0.2)))
        joined = " ".join(texts).strip()
        conf = float(np.exp(np.mean(probs))) if probs else 0.0
        return joined, min(1.0, max(0.0, conf))

    async def run_microphone(self) -> None:
        """Streams mic audio through Silero VAD and transcribes completed utterances."""
        import sounddevice as sd  # type: ignore
        import torch  # type: ignore

        self._load_models()
        self._running = True
        loop = asyncio.get_running_loop()
        audio_q: asyncio.Queue[np.ndarray] = asyncio.Queue()

        def callback(indata, frames, time_info, status) -> None:  # type: ignore[no-untyped-def]
            if status:
                logger.warning("audio input status: %s", status)
            chunk = np.copy(indata[:, 0]).astype(np.float32)
            loop.call_soon_threadsafe(audio_q.put_nowait, chunk)

        utterance_chunks: list[np.ndarray] = []
        speaking = False
        last_voice_ts = 0.0

        with sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=1,
            blocksize=self.config.chunk_samples,
            dtype="float32",
            callback=callback,
        ):
            while self._running:
                chunk = await audio_q.get()
                tensor = torch.from_numpy(chunk)
                prob = float(self._vad_model(tensor, self.config.sample_rate).item())
                now = time.monotonic()

                if prob >= self.config.vad_threshold:
                    if not speaking:
                        speaking = True
                        self.trigger_barge_in()
                    utterance_chunks.append(chunk)
                    last_voice_ts = now
                elif speaking:
                    utterance_chunks.append(chunk)
                    if now - last_voice_ts >= self.config.silence_hangover_sec:
                        speaking = False
                        self.clear_barge_in()
                        audio_buf = np.concatenate(utterance_chunks)
                        utterance_chunks.clear()
                        duration = len(audio_buf) / float(self.config.sample_rate)
                        text, conf = await asyncio.to_thread(self._transcribe_audio, audio_buf)
                        if text:
                            words = text.split()
                            if conf < self.config.min_confidence or len(words) < self.config.min_words:
                                logger.debug("dropped low-confidence/short ASR (conf=%.2f): %s", conf, text)
                                continue
                            if self.config.wake_words and not any(
                                w in text.lower() for w in self.config.wake_words
                            ):
                                logger.debug("dropped transcript without wake word: %s", text)
                                continue
                            await self.inject_transcript(
                                text, confidence=conf, duration_sec=duration, barge_in=False
                            )

    def stop(self) -> None:
        self._running = False
