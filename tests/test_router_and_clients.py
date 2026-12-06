from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx

from runtime.app import create_app
from runtime.config import RuntimeConfig
from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.core.qwen_client import QwenClient, QwenConfig
from runtime.core.router import Gear, SalienceRouter
from runtime.memory.vector_store import MemoryStore
from runtime.sensory.mouth import MouthActuator


def test_qwen_client_payload_and_vision() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Ready in reflex mode."}}]},
        )

    async def _run() -> None:
        client = QwenClient(
            QwenConfig(),
            transport=httpx.MockTransport(handler),
        )
        try:
            reply = await client.chat(
                "What do you see?",
                image_jpeg=b"\xff\xd8\xff\xe0test",
                enable_thinking=False,
                reasoning_effort="low",
            )
            assert reply == "Ready in reflex mode."
        finally:
            await client.close()

    asyncio.run(_run())
    assert len(captured) == 1
    payload = captured[0]
    assert payload["chat_template_kwargs"] == {
        "enable_thinking": False,
        "reasoning_effort": "low",
    }
    user_msg = payload["messages"][-1]["content"]
    assert isinstance(user_msg, list)
    assert user_msg[1]["type"] == "image_url"
    assert user_msg[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_router_gear1_and_gear2_escalation(tmp_path: Path) -> None:
    qwen_calls: list[dict] = []
    claude_calls: list[dict] = []
    spoken_lines: list[str] = []

    def qwen_handler(request: httpx.Request) -> httpx.Response:
        qwen_calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "All systems nominal."}}]},
        )

    def claude_handler(request: httpx.Request) -> httpx.Response:
        claude_calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Refactored VMM allocator plan."}],
            },
        )

    async def sink(chunk: str) -> None:
        spoken_lines.append(chunk)

    async def _run() -> None:
        store = MemoryStore(tmp_path / "router.db")
        store.add_fact(
            "gpu.tdp",
            "Target TDP is 30W with 28.5W hard ceiling.",
            salience=0.95,
            pinned=True,
        )
        qwen = QwenClient(QwenConfig(), transport=httpx.MockTransport(qwen_handler))
        claude = ClaudeBridge(
            ClaudeConfig(api_key="test-key"),
            transport=httpx.MockTransport(claude_handler),
        )
        mouth = MouthActuator(tts_sink=sink)
        router = SalienceRouter(
            memory_store=store,
            qwen_client=qwen,
            claude_bridge=claude,
            mouth=mouth,
        )
        try:
            g1 = await router.handle_input("hey how is the temperature looking?")
            assert g1.decision.gear == Gear.GEAR_1_REFLEX
            assert g1.reflex_response == "All systems nominal."

            g2 = await router.handle_input(
                "Please refactor the CUDA VMM pool eviction architecture.",
                frame_jpeg=b"\xff\xd8\xff\xe0frame",
                await_escalation=True,
            )
            assert g2.decision.gear == Gear.GEAR_2_CLAUDE
            assert g2.escalation_result is not None
            assert g2.escalation_result.text == "Refactored VMM allocator plan."
            assert any("Claude" in line for line in spoken_lines)
        finally:
            await qwen.close()
            await claude.close()
            store.close()

    asyncio.run(_run())
    assert len(qwen_calls) == 1
    assert len(claude_calls) == 1
    blocks = claude_calls[0]["messages"][0]["content"]
    assert blocks[0]["type"] == "image"
    assert "30W" in blocks[1]["text"]


def test_claude_sleep_consolidation(tmp_path: Path) -> None:
    def sleep_handler(_request: httpx.Request) -> httpx.Response:
        body = {
            "deduplicated_facts": [
                {
                    "key": "gpu.governor",
                    "content": "30W TDP governor uses cuMemUnmap on lowest-salience slots.",
                    "category": "kernel",
                    "salience": 0.96,
                    "pinned": True,
                }
            ],
            "obsolete_fact_ids": [1],
            "script_patches": [{"path": "scripts/start_qwen.sh", "issue": "none", "patch": ""}],
            "recurring_errors": ["nvml poll spike"],
            "summary": "Merged 2 duplicate GPU governor facts.",
        }
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": json.dumps(body)}]},
        )

    async def _run() -> None:
        store = MemoryStore(tmp_path / "sleep.db")
        old_id = store.add_fact("old.dup", "Old duplicate governor note", salience=0.8)
        assert old_id == 1
        store.add_episode("ears", "Governor evicted slot 4 at 28.6W", salience=0.9)

        claude = ClaudeBridge(
            ClaudeConfig(api_key="test-key"),
            transport=httpx.MockTransport(sleep_handler),
        )
        try:
            report = await claude.run_sleep_consolidation(store, min_salience=0.6)
            assert report.episodes_reviewed == 1
            assert report.facts_upserted == 1
            assert report.facts_deleted == 1
            assert report.recurring_errors == ["nvml poll spike"]
            assert store.get_fact(old_id) is None
            assert store.stats()["sleep_runs"] == 1
        finally:
            await claude.close()
            store.close()

    asyncio.run(_run())


def test_fastapi_app_memory_endpoints(tmp_path: Path) -> None:
    cfg = RuntimeConfig(memory_db_path=tmp_path / "app.db", decay_rate=0.2)
    app = create_app(cfg)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_add = client.post(
            "/memory/events",
            json={"source": "ears", "content": "transient ping", "salience": 0.15},
        )
        assert r_add.status_code == 200

        r_decay = client.post("/memory/decay")
        assert r_decay.status_code == 200
        assert r_decay.json()["purged_episodes"] == 1


def test_long_casual_banter_stays_on_gear1(tmp_path: Path) -> None:
    async def _run() -> None:
        store = MemoryStore(tmp_path / "banter.db")
        qwen = QwenClient(
            QwenConfig(),
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"choices": [{"message": {"content": "Got it."}}]})
            ),
        )
        claude = ClaudeBridge(
            ClaudeConfig(api_key="test-key"),
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(500, json={"error": "should not call claude"})
            ),
        )
        router = SalienceRouter(memory_store=store, qwen_client=qwen, claude_bridge=claude)
        try:
            long_banter = " ".join(["hey yeah I was just chatting about lunch and coffee today"] * 6)
            decision = await router.classify(long_banter)
            assert decision.gear == Gear.GEAR_1_REFLEX
        finally:
            await qwen.close()
            await claude.close()
            store.close()

    asyncio.run(_run())
