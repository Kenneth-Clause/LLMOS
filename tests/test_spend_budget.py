from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from runtime.app import create_app
from runtime.config import RuntimeConfig
from runtime.core.budget import BudgetConfig, BudgetExceededError, SpendTracker
from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.memory.vector_store import MemoryStore


def test_spend_tracker_records_and_enforces_daily_cap(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Done"}],
                "usage": {"input_tokens": 10000, "output_tokens": 2000},
            },
        )

    async def _run() -> None:
        store = MemoryStore(tmp_path / "budget.db")
        tracker = SpendTracker(
            store,
            BudgetConfig(
                daily_limit_usd=0.05,
                monthly_limit_usd=5.00,
                input_cost_per_1m=3.00,
                output_cost_per_1m=15.00,
            ),
        )
        bridge = ClaudeBridge(
            ClaudeConfig(api_key="test-key"),
            transport=httpx.MockTransport(handler),
            budget_tracker=tracker,
        )
        try:
            # 10k * $3/1M + 2k * $15/1M = $0.03 + $0.03 = $0.06 > $0.05 daily cap
            res = await bridge.escalate("First request")
            assert res.input_tokens == 10000
            assert res.output_tokens == 2000
            assert abs(res.cost_usd - 0.06) < 1e-6

            st = tracker.status()
            assert st["calls_today"] == 1
            assert st["blocked"] is True

            with pytest.raises(BudgetExceededError):
                await bridge.escalate("Second request must be blocked")

            assert calls == 1
        finally:
            await bridge.close()
            store.close()

    asyncio.run(_run())


def test_budget_endpoints_and_live_limit_update(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        memory_db_path=tmp_path / "app_budget.db",
        claude_daily_budget_usd=0.0,
        claude_monthly_budget_usd=10.0,
    )
    app = create_app(cfg, enable_sensory=False, dry_tts=True)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["budget"]["blocked"] is True

        # Sleep / self-rewrite should fail fast with HTTP 402 when daily cap is $0.00
        app.state.store.add_episode("ears", "High salience log", salience=0.9)
        r_sleep = client.post("/sleep", json={"lookback_hours": 24, "min_salience": 0.5})
        assert r_sleep.status_code == 402

        r_upd = client.post(
            "/budget/limits",
            json={"daily_limit_usd": 2.50, "monthly_limit_usd": 25.0},
        )
        assert r_upd.status_code == 200
        assert r_upd.json()["daily_limit_usd"] == 2.5
        assert r_upd.json()["blocked"] is False

        r_status = client.get("/budget/status")
        assert r_status.status_code == 200
        assert r_status.json()["monthly_limit_usd"] == 25.0
