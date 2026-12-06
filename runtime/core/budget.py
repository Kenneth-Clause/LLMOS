from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
import time
from typing import Any

from runtime.memory.vector_store import MemoryStore


class BudgetExceededError(RuntimeError):
    """Raised before making a paid API call when daily or monthly budget is exhausted."""

    def __init__(self, message: str, status: dict[str, Any]) -> None:
        super().__init__(message)
        self.status = status


@dataclass(slots=True)
class BudgetConfig:
    daily_limit_usd: float = 1.00
    monthly_limit_usd: float = 15.00
    input_cost_per_1m: float = 3.00
    output_cost_per_1m: float = 15.00
    reserve_per_call_usd: float = 0.01

    @classmethod
    def from_env(cls) -> BudgetConfig:
        return cls(
            daily_limit_usd=float(os.getenv("CLAUDE_DAILY_BUDGET_USD", "1.00")),
            monthly_limit_usd=float(os.getenv("CLAUDE_MONTHLY_BUDGET_USD", "15.00")),
            input_cost_per_1m=float(os.getenv("CLAUDE_INPUT_USD_PER_1M", "3.00")),
            output_cost_per_1m=float(os.getenv("CLAUDE_OUTPUT_USD_PER_1M", "15.00")),
        )


class SpendTracker:
    """SQLite-backed Anthropic spend ledger with hard daily & monthly caps."""

    def __init__(self, store: MemoryStore, config: BudgetConfig | None = None) -> None:
        self.store = store
        self.config = config or BudgetConfig.from_env()

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        in_cost = (max(0, input_tokens) / 1_000_000.0) * self.config.input_cost_per_1m
        out_cost = (max(0, output_tokens) / 1_000_000.0) * self.config.output_cost_per_1m
        return round(in_cost + out_cost, 6)

    @staticmethod
    def _utc_day_start(ts: float) -> float:
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc).timestamp()

    def status(self, now: float | None = None) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        day_start = self._utc_day_start(ts)
        month_start = ts - 30.0 * 86400.0

        with self.store._lock:
            row_day = self.store._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0), COUNT(*) FROM api_usage WHERE created_at >= ?",
                (day_start,),
            ).fetchone()
            row_month = self.store._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM api_usage WHERE created_at >= ?",
                (month_start,),
            ).fetchone()
            row_total = self.store._conn.execute("SELECT COUNT(*) FROM api_usage").fetchone()

        daily_spent = float(row_day[0])
        calls_today = int(row_day[1])
        monthly_spent = float(row_month[0])
        total_calls = int(row_total[0])

        d_limit = max(0.0, float(self.config.daily_limit_usd))
        m_limit = max(0.0, float(self.config.monthly_limit_usd))
        daily_rem = max(0.0, d_limit - daily_spent)
        monthly_rem = max(0.0, m_limit - monthly_spent)

        daily_pct = round((daily_spent / d_limit) * 100.0, 1) if d_limit > 0 else 100.0
        monthly_pct = round((monthly_spent / m_limit) * 100.0, 1) if m_limit > 0 else 100.0
        blocked = (
            d_limit <= 0.0
            or m_limit <= 0.0
            or daily_spent >= d_limit
            or monthly_spent >= m_limit
        )

        return {
            "daily_spent_usd": round(daily_spent, 6),
            "daily_limit_usd": round(d_limit, 4),
            "daily_remaining_usd": round(daily_rem, 6),
            "daily_pct": daily_pct,
            "monthly_spent_usd": round(monthly_spent, 6),
            "monthly_limit_usd": round(m_limit, 4),
            "monthly_remaining_usd": round(monthly_rem, 6),
            "monthly_pct": monthly_pct,
            "calls_today": calls_today,
            "total_calls": total_calls,
            "blocked": blocked,
        }

    def check_budget(self, estimated_usd: float | None = None) -> None:
        st = self.status()
        reserve = (
            estimated_usd
            if estimated_usd is not None
            else self.config.reserve_per_call_usd
        )
        if st["daily_limit_usd"] <= 0.0 or (
            st["daily_spent_usd"] + reserve > st["daily_limit_usd"]
            and st["daily_spent_usd"] >= st["daily_limit_usd"]
        ) or st["daily_spent_usd"] >= st["daily_limit_usd"]:
            raise BudgetExceededError(
                f"Daily Claude budget reached (${st['daily_spent_usd']:.4f} / ${st['daily_limit_usd']:.2f}).",
                st,
            )
        if st["monthly_limit_usd"] <= 0.0 or st["monthly_spent_usd"] >= st["monthly_limit_usd"]:
            raise BudgetExceededError(
                f"Monthly Claude budget reached (${st['monthly_spent_usd']:.4f} / ${st['monthly_limit_usd']:.2f}).",
                st,
            )

    def record(
        self,
        model: str,
        purpose: str,
        input_tokens: int,
        output_tokens: int,
        *,
        now: float | None = None,
    ) -> float:
        ts = now if now is not None else time.time()
        cost = self.estimate_cost(input_tokens, output_tokens)
        with self.store._lock:
            self.store._conn.execute(
                """
                INSERT INTO api_usage (provider, model, purpose, input_tokens, output_tokens, cost_usd, created_at)
                VALUES ('anthropic', ?, ?, ?, ?, ?, ?)
                """,
                (model, purpose, int(input_tokens), int(output_tokens), cost, ts),
            )
            self.store._conn.commit()
        return cost

    def update_limits(
        self,
        *,
        daily_limit_usd: float | None = None,
        monthly_limit_usd: float | None = None,
    ) -> dict[str, Any]:
        if daily_limit_usd is not None:
            self.config.daily_limit_usd = max(0.0, float(daily_limit_usd))
        if monthly_limit_usd is not None:
            self.config.monthly_limit_usd = max(0.0, float(monthly_limit_usd))
        return self.status()
