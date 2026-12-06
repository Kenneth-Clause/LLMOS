from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
import time
from typing import TYPE_CHECKING, Any

import httpx

from runtime.memory.vector_store import MemoryRecord, MemoryStore

if TYPE_CHECKING:
    from runtime.core.budget import SpendTracker


@dataclass(slots=True)
class ClaudeConfig:
    api_key: str = ""
    model: str = "claude-sonnet-5-5"
    api_url: str = "https://api.anthropic.com/v1/messages"
    anthropic_version: str = "2023-06-01"
    max_tokens: int = 2048
    timeout_sec: float = 60.0

    @classmethod
    def from_env(cls) -> ClaudeConfig:
        return cls(
            api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
        )


@dataclass(slots=True)
class EscalationResult:
    text: str
    model: str
    memory_ids_used: list[int] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(slots=True)
class SleepReport:
    episodes_reviewed: int = 0
    facts_upserted: int = 0
    facts_deleted: int = 0
    script_patches: list[dict[str, Any]] = field(default_factory=list)
    recurring_errors: list[str] = field(default_factory=list)
    summary: str = ""
    dry_run: bool = False


class ClaudeBridge:
    """Async escalation bridge (Gear 2) and nightly sleep memory consolidation job."""

    def __init__(
        self,
        config: ClaudeConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        budget_tracker: SpendTracker | None = None,
    ) -> None:
        self.config = config or ClaudeConfig.from_env()
        self.budget_tracker = budget_tracker
        self._client = httpx.AsyncClient(
            timeout=self.config.timeout_sec,
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.config.api_key,
            "anthropic-version": self.config.anthropic_version,
            "content-type": "application/json",
        }

    @staticmethod
    def _format_memory_context(memory_rows: list[MemoryRecord]) -> str:
        if not memory_rows:
            return "(no matching memory rows)"
        lines: list[str] = []
        for row in memory_rows:
            tag = f"{row.item_type}#{row.item_id}"
            if row.key:
                tag += f" [{row.key}]"
            lines.append(
                f"- {tag} (salience={row.salience:.2f}, pinned={row.pinned}): {row.content}"
            )
        return "\n".join(lines)

    async def escalate(
        self,
        prompt: str,
        *,
        memory_rows: list[MemoryRecord] | None = None,
        image_jpeg: bytes | None = None,
        system_prompt: str | None = None,
    ) -> EscalationResult:
        """Dispatches a deep engineering/creation task to Claude with SQLite context + frame."""
        rows = memory_rows or []
        content_blocks: list[dict[str, Any]] = []

        if image_jpeg is not None:
            content_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.b64encode(image_jpeg).decode("ascii"),
                    },
                }
            )

        context_block = self._format_memory_context(rows)
        content_blocks.append(
            {
                "type": "text",
                "text": (
                    f"Relevant SQLite Memory Context:\n{context_block}\n\n"
                    f"User Request:\n{prompt}"
                ),
            }
        )

        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": [{"role": "user", "content": content_blocks}],
        }
        if system_prompt:
            payload["system"] = system_prompt

        if self.budget_tracker is not None:
            self.budget_tracker.check_budget()

        resp = await self._client.post(
            self.config.api_url,
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        model_used = str(data.get("model", self.config.model))
        cost_usd = 0.0
        if self.budget_tracker is not None:
            cost_usd = self.budget_tracker.record(model_used, "escalate", in_tok, out_tok)

        parts = [
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        ]
        return EscalationResult(
            text="\n".join(p for p in parts if p).strip(),
            model=model_used,
            memory_ids_used=[r.item_id for r in rows],
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost_usd,
        )

    async def run_sleep_consolidation(
        self,
        memory_store: MemoryStore,
        *,
        lookback_hours: float = 24.0,
        min_salience: float = 0.6,
        dry_run: bool = False,
    ) -> SleepReport:
        """Sends high-salience SQLite logs to Claude to deduplicate facts & flag errors."""
        started_at = time.time()
        since_ts = started_at - lookback_hours * 3600.0
        logs = memory_store.get_high_salience_logs(
            since_ts=since_ts,
            min_salience=min_salience,
        )
        episodes = logs["episodes"]
        facts = logs["facts"]

        if not episodes and not facts:
            return SleepReport(summary="No high-salience logs to consolidate.", dry_run=dry_run)

        digest = {
            "episodes": [
                {
                    "id": e.item_id,
                    "source": e.source,
                    "salience": round(e.salience, 3),
                    "content": e.content,
                }
                for e in episodes
            ],
            "facts": [
                {
                    "id": f.item_id,
                    "key": f.key,
                    "category": f.category,
                    "salience": round(f.salience, 3),
                    "pinned": f.pinned,
                    "content": f.content,
                }
                for f in facts
            ],
        }

        sys_prompt = (
            "You are the neuro-os nightly memory consolidation daemon. "
            "Return ONLY valid JSON with keys: "
            "deduplicated_facts (list of {key, content, category, salience, pinned}), "
            "obsolete_fact_ids (list of integer IDs to remove), "
            "script_patches (list of {path, issue, patch}), "
            "recurring_errors (list of strings), "
            "summary (string)."
        )

        if self.budget_tracker is not None:
            self.budget_tracker.check_budget()

        resp = await self._client.post(
            self.config.api_url,
            headers=self._headers(),
            json={
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "system": sys_prompt,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Consolidate these high-salience logs:\n"
                            + json.dumps(digest, indent=2)
                        ),
                    }
                ],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        if self.budget_tracker is not None:
            usage = data.get("usage") or {}
            self.budget_tracker.record(
                str(data.get("model", self.config.model)),
                "sleep",
                int(usage.get("input_tokens", 0)),
                int(usage.get("output_tokens", 0)),
            )
        raw_text = "\n".join(
            b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
        ).strip()
        consolidated = json.loads(raw_text)

        report = SleepReport(
            episodes_reviewed=len(episodes),
            script_patches=list(consolidated.get("script_patches", [])),
            recurring_errors=list(consolidated.get("recurring_errors", [])),
            summary=str(consolidated.get("summary", "")),
            dry_run=dry_run,
        )

        if not dry_run:
            for item in consolidated.get("deduplicated_facts", []):
                memory_store.add_fact(
                    key=str(item["key"]),
                    content=str(item["content"]),
                    category=str(item.get("category", "consolidated")),
                    salience=float(item.get("salience", 0.90)),
                    pinned=bool(item.get("pinned", False)),
                )
                report.facts_upserted += 1

            obsolete_ids = [int(i) for i in consolidated.get("obsolete_fact_ids", [])]
            report.facts_deleted = memory_store.delete_facts(obsolete_ids)

            memory_store.record_sleep_run(
                started_at=started_at,
                completed_at=time.time(),
                episodes_reviewed=report.episodes_reviewed,
                facts_merged=report.facts_upserted,
                summary=report.summary,
            )

        return report
