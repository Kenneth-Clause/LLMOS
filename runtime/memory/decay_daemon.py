from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import time

from runtime.memory.vector_store import MemoryStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DecayConfig:
    interval_sec: float = 5.0
    decay_rate: float = 0.05
    fact_decay_multiplier: float = 0.5
    purge_threshold: float = 0.10
    max_episodes: int = 5000
    max_facts: int = 2000
    grace_period_sec: float = 0.0


@dataclass(slots=True)
class DecayReport:
    decayed_episodes: int = 0
    decayed_facts: int = 0
    purged_episodes: int = 0
    purged_facts: int = 0
    lru_evicted_episodes: int = 0
    lru_evicted_facts: int = 0


class DecayDaemon:
    """Background subtractive weakening & LRU eviction daemon for MemoryStore."""

    def __init__(self, store: MemoryStore, config: DecayConfig | None = None) -> None:
        self.store = store
        self.config = config or DecayConfig()
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def run_once(self, now: float | None = None) -> DecayReport:
        ts = now if now is not None else time.time()
        cutoff = ts - self.config.grace_period_sec
        report = DecayReport()

        with self.store._lock:
            conn = self.store._conn

            # 1. Subtractive decay for unpinned rows past grace period.
            cur_ep = conn.execute(
                """
                UPDATE episodes
                SET salience = MAX(0.0, salience - ?)
                WHERE pinned = 0 AND last_accessed <= ?
                """,
                (self.config.decay_rate, cutoff),
            )
            report.decayed_episodes = cur_ep.rowcount

            fact_decay = self.config.decay_rate * self.config.fact_decay_multiplier
            cur_fact = conn.execute(
                """
                UPDATE facts
                SET salience = MAX(0.0, salience - ?)
                WHERE pinned = 0 AND last_accessed <= ?
                """,
                (fact_decay, cutoff),
            )
            report.decayed_facts = cur_fact.rowcount

            # 2. Purge rows that fell below threshold and remove orphaned embeddings.
            purged_ep_ids = [
                int(r[0])
                for r in conn.execute(
                    "SELECT id FROM episodes WHERE pinned = 0 AND salience < ?",
                    (self.config.purge_threshold,),
                ).fetchall()
            ]
            if purged_ep_ids:
                placeholders = ",".join("?" for _ in purged_ep_ids)
                conn.execute(f"DELETE FROM episodes WHERE id IN ({placeholders})", purged_ep_ids)
                conn.execute(
                    f"DELETE FROM embeddings WHERE item_type = 'episode' AND item_id IN ({placeholders})",
                    purged_ep_ids,
                )
                report.purged_episodes = len(purged_ep_ids)

            purged_fact_ids = [
                int(r[0])
                for r in conn.execute(
                    "SELECT id FROM facts WHERE pinned = 0 AND salience < ?",
                    (self.config.purge_threshold,),
                ).fetchall()
            ]
            if purged_fact_ids:
                placeholders = ",".join("?" for _ in purged_fact_ids)
                conn.execute(f"DELETE FROM facts WHERE id IN ({placeholders})", purged_fact_ids)
                conn.execute(
                    f"DELETE FROM embeddings WHERE item_type = 'fact' AND item_id IN ({placeholders})",
                    purged_fact_ids,
                )
                report.purged_facts = len(purged_fact_ids)

            # 3. Enforce max row caps via lowest-salience / oldest-accessed LRU eviction.
            report.lru_evicted_episodes = self._evict_overflow(
                conn, table="episodes", item_type="episode", max_rows=self.config.max_episodes
            )
            report.lru_evicted_facts = self._evict_overflow(
                conn, table="facts", item_type="fact", max_rows=self.config.max_facts
            )

            conn.commit()

        return report

    @staticmethod
    def _evict_overflow(conn, *, table: str, item_type: str, max_rows: int) -> int:
        total = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        overflow = total - max_rows
        if overflow <= 0:
            return 0
        victim_ids = [
            int(r[0])
            for r in conn.execute(
                f"""
                SELECT id FROM {table}
                WHERE pinned = 0
                ORDER BY salience ASC, last_accessed ASC
                LIMIT ?
                """,
                (overflow,),
            ).fetchall()
        ]
        if not victim_ids:
            return 0
        placeholders = ",".join("?" for _ in victim_ids)
        conn.execute(f"DELETE FROM {table} WHERE id IN ({placeholders})", victim_ids)
        conn.execute(
            f"DELETE FROM embeddings WHERE item_type = ? AND item_id IN ({placeholders})",
            [item_type, *victim_ids],
        )
        return len(victim_ids)

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="memory-decay-daemon")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                report = self.run_once()
                if report.purged_episodes or report.purged_facts or report.lru_evicted_episodes:
                    logger.info("memory decay tick: %s", report)
            except Exception:
                logger.exception("error during memory decay tick")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.config.interval_sec)
            except asyncio.TimeoutError:
                continue
