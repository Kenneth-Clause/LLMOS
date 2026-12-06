from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from runtime.core.budget import BudgetConfig, SpendTracker
from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.core.repo_sync import RepoSync
from runtime.core.self_modify import PatchEdit, SelfModifier
from runtime.memory.vector_store import MemoryStore


async def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the neuro-os nightly Claude sleep consolidation job."
    )
    parser.add_argument("--db", type=Path, default=Path("data/neuro_os.db"))
    parser.add_argument("--lookback-hours", type=float, default=24.0)
    parser.add_argument("--min-salience", type=float, default=0.6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--apply-patches",
        action="store_true",
        help="Apply test-gated search/replace script_patches proposed by Claude.",
    )
    args = parser.parse_args()

    store = MemoryStore(args.db)
    budget = SpendTracker(store, BudgetConfig.from_env())
    bridge = ClaudeBridge(ClaudeConfig.from_env(), budget_tracker=budget)
    try:
        report = await bridge.run_sleep_consolidation(
            store,
            lookback_hours=args.lookback_hours,
            min_salience=args.min_salience,
            dry_run=args.dry_run,
        )
        out: dict[str, object] = {"sleep_report": asdict(report)}

        if args.apply_patches and report.script_patches and not args.dry_run:
            edits = [
                PatchEdit(
                    path=str(p["path"]),
                    search=str(p.get("search", "")),
                    replace=str(p.get("replace", "")),
                    rationale=str(p.get("issue", "")),
                )
                for p in report.script_patches
                if p.get("path") and p.get("replace") is not None and p.get("search")
            ]
            if edits:
                repo_root = Path.cwd()
                modifier = SelfModifier(repo_root, bridge, RepoSync(repo_root))
                branch = "self/sleep-" + datetime.now(timezone.utc).strftime("%Y%m%d")
                rw = modifier.apply_and_verify(
                    "Nightly sleep script patch consolidation",
                    edits,
                    summary=report.summary,
                    target_branch=branch,
                )
                out["patch_result"] = asdict(rw)

        print(json.dumps(out, indent=2))
    finally:
        await bridge.close()
        store.close()


if __name__ == "__main__":
    asyncio.run(_main())
