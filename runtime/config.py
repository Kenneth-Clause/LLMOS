from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(slots=True)
class RuntimeConfig:
    """Environment-backed configuration for the neuro-os runtime."""

    qwen_base_url: str = "http://127.0.0.1:8080"
    qwen_model: str = "Qwen4-35B-A3B"
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-5-5"
    claude_daily_budget_usd: float = 1.00
    claude_monthly_budget_usd: float = 15.00
    claude_input_usd_per_1m: float = 3.00
    claude_output_usd_per_1m: float = 15.00
    memory_db_path: Path = Path("data/neuro_os.db")
    decay_interval_sec: float = 5.0
    decay_rate: float = 0.02
    purge_threshold: float = 0.10

    @classmethod
    def from_env(cls) -> RuntimeConfig:
        return cls(
            qwen_base_url=os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8080"),
            qwen_model=os.getenv("QWEN_MODEL", "Qwen4-35B-A3B"),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            claude_model=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
            claude_daily_budget_usd=float(os.getenv("CLAUDE_DAILY_BUDGET_USD", "1.00")),
            claude_monthly_budget_usd=float(os.getenv("CLAUDE_MONTHLY_BUDGET_USD", "15.00")),
            claude_input_usd_per_1m=float(os.getenv("CLAUDE_INPUT_USD_PER_1M", "3.00")),
            claude_output_usd_per_1m=float(os.getenv("CLAUDE_OUTPUT_USD_PER_1M", "15.00")),
            memory_db_path=Path(os.getenv("MEMORY_DB_PATH", "data/neuro_os.db")),
            decay_interval_sec=float(os.getenv("DECAY_INTERVAL_SEC", "5.0")),
            decay_rate=float(os.getenv("DECAY_RATE", "0.02")),
            purge_threshold=float(os.getenv("PURGE_THRESHOLD", "0.10")),
        )
