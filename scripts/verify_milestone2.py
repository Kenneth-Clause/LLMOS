from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

from runtime.memory.decay_daemon import DecayConfig, DecayDaemon
from runtime.memory.vector_store import MemoryStore


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="neuro_m2_") as tmpdir:
        db_path = Path(tmpdir) / "milestone2.db"
        store = MemoryStore(db_path)
        try:
            t0 = time.perf_counter()
            for i in range(950):
                store.add_episode(
                    "eyes",
                    f"low-salience ambient noise frame #{i}",
                    salience=0.25,
                    now=1000.0 + i,
                )
            for i in range(30):
                store.add_fact(
                    key=f"governor.invariant.{i}",
                    content=f"Kernel rule #{i}: evict coldest VMM slot above 28.5W ceiling",
                    salience=0.95,
                    pinned=True,
                    now=2000.0 + i,
                )
            for i in range(20):
                store.add_episode(
                    "ears",
                    f"high-salience engineering decision #{i}: CUDA VMM pooling",
                    salience=0.90,
                    pinned=False,
                    now=2100.0 + i,
                )
            ingest_ms = (time.perf_counter() - t0) * 1000.0

            before = store.stats()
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
            purged_total = 0
            for tick in range(3):
                report = daemon.run_once(now=3000.0 + tick)
                purged_total += report.purged_episodes + report.purged_facts

            after = store.stats()
            t_search = time.perf_counter()
            hits = store.search("evict coldest VMM slot 28.5W", limit=5)
            search_ms = (time.perf_counter() - t_search) * 1000.0

            assert before["episodes"] + before["facts"] == 1000
            assert purged_total == 950, f"expected 950 purged, got {purged_total}"
            assert after["episodes"] == 20
            assert after["facts"] == 30
            assert after["embeddings"] == 50
            assert len(hits) > 0 and any(h.pinned for h in hits)

            print(
                json.dumps(
                    {
                        "milestone": 2,
                        "status": "PASS",
                        "events_ingested": 1000,
                        "ingest_ms": round(ingest_ms, 2),
                        "purged_noise": purged_total,
                        "retained_episodes": after["episodes"],
                        "retained_pinned_facts": after["pinned_facts"],
                        "search_ms": round(search_ms, 2),
                        "top_hit": hits[0].content,
                    },
                    indent=2,
                )
            )
        finally:
            store.close()


if __name__ == "__main__":
    main()
