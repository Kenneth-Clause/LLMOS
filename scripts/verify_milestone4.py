from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile

import httpx

from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.core.qwen_client import QwenClient, QwenConfig
from runtime.core.router import Gear, SalienceRouter
from runtime.memory.vector_store import MemoryStore
from runtime.sensory.mouth import MouthActuator


def _mock_claude_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content.decode("utf-8"))
    system_text = body.get("system", "")
    if "consolidation" in system_text.lower():
        payload = {
            "deduplicated_facts": [
                {
                    "key": "kernel.tdp.policy",
                    "content": "Hold GPU power under 28.5W ceiling via cuMemUnmap of cold slots.",
                    "category": "kernel",
                    "salience": 0.96,
                    "pinned": True,
                }
            ],
            "obsolete_fact_ids": [1],
            "script_patches": [
                {
                    "path": "scripts/start_qwen.ps1",
                    "issue": "Ensure model path matches 4 GiB VRAM budget",
                    "patch": "# verified",
                }
            ],
            "recurring_errors": ["nvml poll transient spike"],
            "summary": "Consolidated duplicate governor notes and flagged transient NVML spikes.",
        }
        return httpx.Response(200, json={"content": [{"type": "text", "text": json.dumps(payload)}]})

    return httpx.Response(
        200,
        json={
            "model": "claude-sonnet-4-20250514",
            "content": [{"type": "text", "text": "Gear 2 escalation complete: VMM eviction plan generated."}],
        },
    )


async def _run() -> None:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    using_live_api = bool(api_key)
    claude_transport = None if using_live_api else httpx.MockTransport(_mock_claude_handler)
    qwen_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})
    )

    with tempfile.TemporaryDirectory(prefix="neuro_m4_") as tmpdir:
        store = MemoryStore(Path(tmpdir) / "milestone4.db")
        old_id = store.add_fact("dup.governor", "Old duplicate governor note", salience=0.8)
        store.add_fact("kernel.tdp.cap", "Hard ceiling is 28.5W inside 30W TDP", salience=0.95, pinned=True)
        store.add_episode("ears", "Observed nvml poll transient spike during VMM remap", salience=0.9)

        qwen = QwenClient(QwenConfig(), transport=qwen_transport)
        claude = ClaudeBridge(
            ClaudeConfig(api_key=api_key or "mock-key"),
            transport=claude_transport,
        )
        handoffs: list[str] = []

        async def record_sink(chunk: str) -> None:
            handoffs.append(chunk)

        router = SalienceRouter(
            memory_store=store,
            qwen_client=qwen,
            claude_bridge=claude,
            mouth=MouthActuator(tts_sink=record_sink),
        )
        try:
            outcome = await router.handle_input(
                "Architect and refactor the CUDA VMM eviction policy for 4 GiB VRAM.",
                await_escalation=True,
            )
            assert outcome.decision.gear == Gear.GEAR_2_CLAUDE
            assert outcome.escalation_result is not None
            assert len(handoffs) >= 1

            sleep_report = await claude.run_sleep_consolidation(store, lookback_hours=24.0, min_salience=0.6)
            assert sleep_report.episodes_reviewed >= 1
            assert store.stats()["sleep_runs"] == 1
            if not using_live_api:
                assert sleep_report.facts_deleted == 1
                assert store.get_fact(old_id) is None

            print(
                json.dumps(
                    {
                        "milestone": 4,
                        "status": "PASS",
                        "mode": "live-anthropic" if using_live_api else "mock-anthropic",
                        "gear2_handoff": handoffs,
                        "escalation_preview": outcome.escalation_result.text[:120],
                        "sleep_episodes_reviewed": sleep_report.episodes_reviewed,
                        "sleep_facts_upserted": sleep_report.facts_upserted,
                        "sleep_facts_deleted": sleep_report.facts_deleted,
                        "sleep_runs_recorded": store.stats()["sleep_runs"],
                    },
                    indent=2,
                )
            )
        finally:
            await qwen.close()
            await claude.close()
            store.close()


if __name__ == "__main__":
    asyncio.run(_run())
