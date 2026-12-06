from __future__ import annotations

from pathlib import Path

from runtime.memory.decay_daemon import DecayConfig, DecayDaemon
from runtime.memory.vector_store import MemoryStore


def test_thousand_synthetic_events_decay_and_pinning(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    store = MemoryStore(db_path)
    try:
        # 950 low-salience noise episodes + 50 high-salience/pinned facts & episodes.
        for i in range(950):
            store.add_episode(
                "eyes",
                f"ambient background flicker event #{i}",
                salience=0.25,
                now=1000.0 + i,
            )

        pinned_ids: list[int] = []
        for i in range(30):
            fid = store.add_fact(
                key=f"core.rule.{i}",
                content=f"Critical 30W TDP governor rule #{i}: evict lowest salience VMM slot first",
                salience=0.95,
                pinned=True,
                now=2000.0 + i,
            )
            pinned_ids.append(fid)

        for i in range(20):
            store.add_episode(
                "ears",
                f"important architectural decision #{i} regarding CUDA VMM pooling",
                salience=0.90,
                pinned=False,
                now=2050.0 + i,
            )

        assert store.stats()["episodes"] == 970
        assert store.stats()["facts"] == 30

        daemon = DecayDaemon(
            store,
            DecayConfig(
                decay_rate=0.08,
                fact_decay_multiplier=0.5,
                purge_threshold=0.10,
                max_episodes=2000,
                max_facts=500,
                grace_period_sec=0.0,
            ),
        )

        # 3 ticks of -0.08 drops 0.25 -> 0.01 (< 0.10 purge threshold), while 0.90 -> 0.66.
        for tick in range(3):
            daemon.run_once(now=3000.0 + tick)

        stats = store.stats()
        assert stats["episodes"] == 20
        assert stats["facts"] == 30
        assert stats["embeddings"] == 50

        for fid in pinned_ids:
            fact = store.get_fact(fid)
            assert fact is not None
            assert fact.pinned is True
            assert fact.salience == 0.95

        hits = store.search("30W TDP governor VMM slot", limit=5)
        assert len(hits) > 0
        assert any(h.item_type == "fact" and h.pinned for h in hits)
    finally:
        store.close()


def test_lru_cap_eviction_and_embedding_cleanup(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "lru.db")
    try:
        for i in range(15):
            store.add_episode(
                "ears",
                f"synthetic utterance {i}",
                salience=0.40 + (i * 0.03),
                now=100.0 + i,
            )

        daemon = DecayDaemon(
            store,
            DecayConfig(
                decay_rate=0.0,
                purge_threshold=0.05,
                max_episodes=5,
            ),
        )
        report = daemon.run_once(now=200.0)
        assert report.lru_evicted_episodes == 10
        assert store.stats()["episodes"] == 5
        assert store.stats()["embeddings"] == 5
    finally:
        store.close()
