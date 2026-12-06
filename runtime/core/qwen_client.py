from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from typing import Any, AsyncIterator

import httpx


@dataclass(slots=True)
class QwenConfig:
    base_url: str = "http://127.0.0.1:8080"
    model: str = "Qwen4-35B-A3B"
    timeout_sec: float = 30.0
    max_tokens: int = 512


class QwenClient:
    """Async OpenAI-compatible client for llama-server (Qwen4-35B-A3B + vision projector)."""

    def __init__(
        self,
        config: QwenConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config or QwenConfig()
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url,
            timeout=self.config.timeout_sec,
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    def build_payload(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_jpeg: bytes | None = None,
        enable_thinking: bool = False,
        reasoning_effort: str = "low",
        stream: bool = False,
        max_tokens: int | None = None,
        temperature: float = 0.4,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if image_jpeg is not None:
            b64 = base64.b64encode(image_jpeg).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                },
            ]
        else:
            user_content = prompt

        messages.append({"role": "user", "content": user_content})

        return {
            "model": self.config.model,
            "messages": messages,
            "stream": stream,
            "temperature": temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
                "reasoning_effort": reasoning_effort,
            },
        }

    async def chat(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_jpeg: bytes | None = None,
        enable_thinking: bool = False,
        reasoning_effort: str = "low",
        max_tokens: int | None = None,
    ) -> str:
        payload = self.build_payload(
            prompt,
            system_prompt=system_prompt,
            image_jpeg=image_jpeg,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            stream=False,
            max_tokens=max_tokens,
        )
        resp = await self._client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    async def stream_chat(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_jpeg: bytes | None = None,
        enable_thinking: bool = False,
        reasoning_effort: str = "low",
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        payload = self.build_payload(
            prompt,
            system_prompt=system_prompt,
            image_jpeg=image_jpeg,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            stream=True,
            max_tokens=max_tokens,
        )
        async with self._client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield str(content)

    async def classify_salience_and_gear(self, prompt: str) -> tuple[float, int, str]:
        """Uses Gear 1 reflex mode to tag salience [0, 1] and choose Gear 1 or 2."""
        sys_prompt = (
            "Respond ONLY with JSON: "
            '{"salience": <float 0..1>, "gear": <1 or 2>, "reason": "<short>"}. '
            "Use gear=2 only for deep coding, architecture, refactoring, or multi-step debugging."
        )
        raw = await self.chat(
            prompt,
            system_prompt=sys_prompt,
            enable_thinking=False,
            reasoning_effort="low",
            max_tokens=96,
        )
        parsed = json.loads(raw)
        salience = max(0.0, min(1.0, float(parsed.get("salience", 0.5))))
        gear = 2 if int(parsed.get("gear", 1)) == 2 else 1
        reason = str(parsed.get("reason", "qwen-classifier"))
        return salience, gear, reason
