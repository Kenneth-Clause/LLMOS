from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from runtime.config import RuntimeConfig
from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.core.qwen_client import QwenClient, QwenConfig
from runtime.core.router import SalienceRouter
from runtime.memory.decay_daemon import DecayConfig, DecayDaemon
from runtime.memory.vector_store import MemoryStore
from runtime.sensory.mouth import MouthActuator


class MemoryEventIn(BaseModel):
    source: str = "synthetic"
    content: str
    salience: float = 0.5
    pinned: bool = False
    as_fact: bool = False
    key: str | None = None


class ReflexIn(BaseModel):
    text: str
    source: str = "api"
    speak: bool = False
    await_escalation: bool = True


class SleepIn(BaseModel):
    lookback_hours: float = 24.0
    min_salience: float = 0.6
    dry_run: bool = True


def create_app(config: RuntimeConfig | None = None) -> FastAPI:
    cfg = config or RuntimeConfig.from_env()
    store = MemoryStore(cfg.memory_db_path)
    decay = DecayDaemon(
        store,
        DecayConfig(
            interval_sec=cfg.decay_interval_sec,
            decay_rate=cfg.decay_rate,
            purge_threshold=cfg.purge_threshold,
        ),
    )
    qwen = QwenClient(QwenConfig(base_url=cfg.qwen_base_url, model=cfg.qwen_model))
    claude = ClaudeBridge(ClaudeConfig(api_key=cfg.anthropic_api_key, model=cfg.claude_model))
    mouth = MouthActuator()
    router = SalienceRouter(
        memory_store=store,
        qwen_client=qwen,
        claude_bridge=claude,
        mouth=mouth,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await decay.start()
        try:
            yield
        finally:
            await decay.stop()
            await qwen.close()
            await claude.close()
            store.close()

    app = FastAPI(title="neuro-os runtime", version="0.1.0", lifespan=lifespan)
    app.state.config = cfg
    app.state.store = store
    app.state.decay = decay
    app.state.router = router

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "memory": store.stats()}

    @app.get("/memory/stats")
    async def memory_stats() -> dict[str, Any]:
        return store.stats()

    @app.post("/memory/events")
    async def add_memory_event(body: MemoryEventIn) -> dict[str, Any]:
        if body.as_fact:
            fact_key = body.key or f"fact:{abs(hash(body.content))}"
            row_id = store.add_fact(
                fact_key,
                body.content,
                salience=body.salience,
                pinned=body.pinned,
            )
            return {"item_type": "fact", "id": row_id}
        row_id = store.add_episode(
            body.source,
            body.content,
            salience=body.salience,
            pinned=body.pinned,
        )
        return {"item_type": "episode", "id": row_id}

    @app.post("/memory/decay")
    async def trigger_decay() -> dict[str, int]:
        report = decay.run_once()
        return {
            "decayed_episodes": report.decayed_episodes,
            "decayed_facts": report.decayed_facts,
            "purged_episodes": report.purged_episodes,
            "purged_facts": report.purged_facts,
            "lru_evicted_episodes": report.lru_evicted_episodes,
            "lru_evicted_facts": report.lru_evicted_facts,
        }

    @app.post("/reflex")
    async def run_reflex(body: ReflexIn) -> dict[str, Any]:
        outcome = await router.handle_input(
            body.text,
            source=body.source,
            speak=body.speak,
            await_escalation=body.await_escalation,
        )
        return {
            "gear": int(outcome.decision.gear),
            "salience": outcome.decision.salience,
            "reason": outcome.decision.reason,
            "episode_id": outcome.episode_id,
            "reflex_response": outcome.reflex_response,
            "escalation_response": (
                outcome.escalation_result.text if outcome.escalation_result else None
            ),
        }

    @app.post("/sleep")
    async def run_sleep(body: SleepIn) -> dict[str, Any]:
        report = await claude.run_sleep_consolidation(
            store,
            lookback_hours=body.lookback_hours,
            min_salience=body.min_salience,
            dry_run=body.dry_run,
        )
        return {
            "episodes_reviewed": report.episodes_reviewed,
            "facts_upserted": report.facts_upserted,
            "facts_deleted": report.facts_deleted,
            "recurring_errors": report.recurring_errors,
            "script_patches": report.script_patches,
            "summary": report.summary,
            "dry_run": report.dry_run,
        }

    return app
