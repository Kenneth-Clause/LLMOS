from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import threading
import time
from typing import Any, Callable, Iterable, Literal

ItemType = Literal["fact", "episode"]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class HashingEmbedder:
    """Deterministic local embedder using signed token and trigram hashing."""

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("embedding dimension must be positive")
        self.dim = dim

    def __call__(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        normalized = text.lower().strip()
        tokens = _TOKEN_RE.findall(normalized)
        features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
        for tok in tokens:
            if len(tok) >= 3:
                for idx in range(len(tok) - 2):
                    features.append((tok[idx : idx + 3], 0.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            bucket = raw % self.dim
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


@dataclass(slots=True)
class MemoryRecord:
    item_type: ItemType
    item_id: int
    content: str
    salience: float
    pinned: bool
    last_accessed: float
    created_at: float
    access_count: int
    key: str | None = None
    category: str | None = None
    source: str | None = None
    score: float = 0.0
    metadata: dict[str, Any] | None = None


def _pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes, dim: int) -> tuple[float, ...]:
    return struct.unpack(f"<{dim}f", blob)


def _cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return dot / denom if denom > 0.0 else 0.0


class MemoryStore:
    """SQLite-backed episodic & factual memory with local vector search."""

    def __init__(
        self,
        db_path: str | Path = "data/neuro_os.db",
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.sqlite_vec_enabled = self._try_load_sqlite_vec()
        self._embed = embed_fn or HashingEmbedder(dim=128)
        self._init_schema()

    def _try_load_sqlite_vec(self) -> bool:
        try:
            import sqlite_vec  # type: ignore

            self._conn.enable_load_extension(True)
            sqlite_vec.load(self._conn)
            self._conn.enable_load_extension(False)
            return True
        except Exception:
            return False

    def _init_schema(self) -> None:
        schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self._lock:
            self._conn.executescript(schema_sql)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _upsert_embedding(self, item_type: ItemType, item_id: int, text: str) -> None:
        vec = self._embed(text)
        blob = _pack_vector(vec)
        self._conn.execute(
            """
            INSERT INTO embeddings (item_type, item_id, dim, vector)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (item_type, item_id)
            DO UPDATE SET dim = excluded.dim, vector = excluded.vector
            """,
            (item_type, item_id, len(vec), sqlite3.Binary(blob)),
        )

    def add_fact(
        self,
        key: str,
        content: str,
        *,
        category: str = "general",
        salience: float = 0.85,
        pinned: bool = False,
        metadata: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> int:
        ts = now if now is not None else time.time()
        clamped = max(0.0, min(1.0, float(salience)))
        meta_json = json.dumps(metadata or {})
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO facts (key, content, category, salience, pinned, access_count, created_at, last_accessed, metadata_json)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    category = excluded.category,
                    salience = MAX(facts.salience, excluded.salience),
                    pinned = MAX(facts.pinned, excluded.pinned),
                    access_count = facts.access_count + 1,
                    last_accessed = excluded.last_accessed,
                    metadata_json = excluded.metadata_json
                """,
                (key, content, category, clamped, int(pinned), ts, ts, meta_json),
            )
            row = self._conn.execute("SELECT id FROM facts WHERE key = ?", (key,)).fetchone()
            fact_id = int(row["id"]) if row is not None else int(cur.lastrowid)
            self._upsert_embedding("fact", fact_id, f"{key} {content}")
            self._conn.commit()
            return fact_id

    def add_episode(
        self,
        source: str,
        content: str,
        *,
        salience: float = 0.50,
        pinned: bool = False,
        metadata: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> int:
        ts = now if now is not None else time.time()
        clamped = max(0.0, min(1.0, float(salience)))
        meta_json = json.dumps(metadata or {})
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO episodes (source, content, salience, pinned, access_count, created_at, last_accessed, metadata_json)
                VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (source, content, clamped, int(pinned), ts, ts, meta_json),
            )
            episode_id = int(cur.lastrowid)
            self._upsert_embedding("episode", episode_id, content)
            self._conn.commit()
            return episode_id

    def get_fact(self, fact_id: int) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            return self._row_to_fact(row) if row is not None else None

    def get_episode(self, episode_id: int) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
            return self._row_to_episode(row) if row is not None else None

    def touch(
        self,
        item_type: ItemType,
        item_id: int,
        *,
        salience_boost: float = 0.05,
        now: float | None = None,
    ) -> None:
        ts = now if now is not None else time.time()
        table = "facts" if item_type == "fact" else "episodes"
        with self._lock:
            self._conn.execute(
                f"""
                UPDATE {table}
                SET salience = MIN(1.0, salience + ?),
                    access_count = access_count + 1,
                    last_accessed = ?
                WHERE id = ?
                """,
                (salience_boost, ts, item_id),
            )
            self._conn.commit()

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        item_type: ItemType | None = None,
        min_salience: float = 0.0,
    ) -> list[MemoryRecord]:
        q_vec = self._embed(query)
        with self._lock:
            if item_type is None:
                emb_rows = self._conn.execute(
                    "SELECT item_type, item_id, dim, vector FROM embeddings"
                ).fetchall()
            else:
                emb_rows = self._conn.execute(
                    "SELECT item_type, item_id, dim, vector FROM embeddings WHERE item_type = ?",
                    (item_type,),
                ).fetchall()

            candidates: list[MemoryRecord] = []
            for emb in emb_rows:
                t: ItemType = emb["item_type"]
                item_id = int(emb["item_id"])
                rec = self.get_fact(item_id) if t == "fact" else self.get_episode(item_id)
                if rec is None or rec.salience < min_salience:
                    continue
                vec = _unpack_vector(emb["vector"], int(emb["dim"]))
                sim = _cosine_similarity(q_vec, vec)
                # Blend semantic similarity with salience so pinned/hot memories rank higher.
                rec.score = 0.75 * sim + 0.25 * rec.salience
                candidates.append(rec)

        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:limit]

    def get_high_salience_logs(
        self,
        *,
        since_ts: float = 0.0,
        min_salience: float = 0.6,
        limit: int = 200,
    ) -> dict[str, list[MemoryRecord]]:
        with self._lock:
            ep_rows = self._conn.execute(
                """
                SELECT * FROM episodes
                WHERE created_at >= ? AND salience >= ?
                ORDER BY salience DESC, created_at DESC
                LIMIT ?
                """,
                (since_ts, min_salience, limit),
            ).fetchall()
            fact_rows = self._conn.execute(
                """
                SELECT * FROM facts
                WHERE salience >= ? OR pinned = 1
                ORDER BY pinned DESC, salience DESC, last_accessed DESC
                LIMIT ?
                """,
                (min_salience, limit),
            ).fetchall()

        return {
            "episodes": [self._row_to_episode(r) for r in ep_rows],
            "facts": [self._row_to_fact(r) for r in fact_rows],
        }

    def list_records(self, *, limit: int = 40) -> dict[str, list[MemoryRecord]]:
        """Returns top facts and most recent episodes for dashboard inspection."""
        with self._lock:
            fact_rows = self._conn.execute(
                """
                SELECT * FROM facts
                ORDER BY pinned DESC, salience DESC, last_accessed DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            ep_rows = self._conn.execute(
                """
                SELECT * FROM episodes
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return {
            "facts": [self._row_to_fact(r) for r in fact_rows],
            "episodes": [self._row_to_episode(r) for r in ep_rows],
        }

    def delete_facts(self, fact_ids: Iterable[int]) -> int:
        ids = [int(i) for i in fact_ids]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            cur = self._conn.execute(f"DELETE FROM facts WHERE id IN ({placeholders})", ids)
            self._conn.execute(
                f"DELETE FROM embeddings WHERE item_type = 'fact' AND item_id IN ({placeholders})",
                ids,
            )
            self._conn.commit()
            return cur.rowcount

    def record_sleep_run(
        self,
        *,
        started_at: float,
        completed_at: float,
        episodes_reviewed: int,
        facts_merged: int,
        summary: str,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO sleep_runs (started_at, completed_at, episodes_reviewed, facts_merged, summary)
                VALUES (?, ?, ?, ?, ?)
                """,
                (started_at, completed_at, episodes_reviewed, facts_merged, summary),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            fact_count = self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            pinned_facts = self._conn.execute(
                "SELECT COUNT(*) FROM facts WHERE pinned = 1"
            ).fetchone()[0]
            episode_count = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            emb_count = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            sleep_count = self._conn.execute("SELECT COUNT(*) FROM sleep_runs").fetchone()[0]
        return {
            "facts": int(fact_count),
            "pinned_facts": int(pinned_facts),
            "episodes": int(episode_count),
            "embeddings": int(emb_count),
            "sleep_runs": int(sleep_count),
            "sqlite_vec_enabled": self.sqlite_vec_enabled,
        }

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            item_type="fact",
            item_id=int(row["id"]),
            key=str(row["key"]),
            category=str(row["category"]),
            content=str(row["content"]),
            salience=float(row["salience"]),
            pinned=bool(row["pinned"]),
            access_count=int(row["access_count"]),
            created_at=float(row["created_at"]),
            last_accessed=float(row["last_accessed"]),
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _row_to_episode(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            item_type="episode",
            item_id=int(row["id"]),
            source=str(row["source"]),
            content=str(row["content"]),
            salience=float(row["salience"]),
            pinned=bool(row["pinned"]),
            access_count=int(row["access_count"]),
            created_at=float(row["created_at"]),
            last_accessed=float(row["last_accessed"]),
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
