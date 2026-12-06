from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path

from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.memory.vector_store import MemoryStore


async def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the neuro-os nightly Claude sleep consolidation job."
    )
    parser.add_argument("--db", type=Path, default=Path("data/neuro_os.db"))
    parser.add_argument("--lookback-hours", type=float, default=24.0)
    parser.add_argument("--min-salience", type=float, default=0.6)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    store = MemoryStore(args.db)
    bridge = ClaudeBridge(ClaudeConfig.from_env())
    try:
        report = await bridge.run_sleep_consolidation(
            store,
            lookback_hours=args.lookback_hours,
            min_salience=args.min_salience,
            dry_run=args.dry_run,
        )
        print(json.dumps(asdict(report), indent=2))
    finally:
        await bridge.close()
        store.close()


if __name__ == "__main__":
    asyncio.run(_main())
