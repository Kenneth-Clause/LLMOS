from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable

from runtime.core.claude_bridge import ClaudeBridge
from runtime.core.repo_sync import RepoSync, audit_text

ALLOWED_PREFIXES: tuple[str, ...] = ("runtime/", "scripts/", "tests/", "kernel/src/")
FORBIDDEN_SEGMENTS: tuple[str, ...] = (".env", ".git", "data/", "bin/", "models/")

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


@dataclass(slots=True)
class PatchEdit:
    path: str
    search: str
    replace: str
    rationale: str = ""


@dataclass(slots=True)
class SelfRewriteResult:
    ok: bool
    goal: str
    summary: str = ""
    applied_files: list[str] = field(default_factory=list)
    dry_run: bool = False
    tests_passed: bool = False
    test_output: str = ""
    rolled_back: bool = False
    branch: str = ""
    commit_sha: str = ""
    pushed: bool = False
    error: str = ""
    audit_violations: list[str] = field(default_factory=list)


class SelfModifier:
    """Test-gated, scrub-guarded self-rewriting engine backed by Claude + RepoSync."""

    def __init__(
        self,
        repo_root: str | Path,
        claude_bridge: ClaudeBridge,
        repo_sync: RepoSync | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.claude_bridge = claude_bridge
        self.repo_sync = repo_sync or RepoSync(self.repo_root)

    def validate_path(self, rel_path: str) -> Path:
        norm = rel_path.replace("\\", "/").lstrip("./")
        if not norm or norm.startswith("/") or ":" in norm.split("/")[0]:
            raise ValueError(f"Absolute or invalid path rejected: {rel_path}")
        if ".." in norm.split("/"):
            raise ValueError(f"Path traversal rejected: {rel_path}")
        for bad in FORBIDDEN_SEGMENTS:
            if norm == bad.rstrip("/") or norm.startswith(bad):
                raise ValueError(f"Forbidden path rejected: {rel_path}")
        if not norm.startswith(ALLOWED_PREFIXES):
            raise ValueError(
                f"Path '{rel_path}' is outside allowed prefixes {ALLOWED_PREFIXES}"
            )

        resolved = (self.repo_root / norm).resolve()
        try:
            resolved.relative_to(self.repo_root)
        except ValueError as exc:
            raise ValueError(f"Symlink escape rejected: {rel_path}") from exc
        return resolved

    @staticmethod
    def _parse_json_response(raw_text: str) -> dict:
        cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
        return json.loads(cleaned)

    async def propose_patches(
        self,
        goal: str,
        target_files: list[str],
        *,
        context_notes: str = "",
    ) -> tuple[list[PatchEdit], str]:
        if not target_files:
            raise ValueError("target_files must not be empty")

        file_sections: list[str] = []
        for rel in target_files:
            abs_path = self.validate_path(rel)
            norm = rel.replace("\\", "/").lstrip("./")
            if abs_path.exists():
                content = abs_path.read_text(encoding="utf-8")
            else:
                content = "<NEW FILE>"
            file_sections.append(f"=== FILE: {norm} ===\n{content}")

        system_prompt = (
            "You are the neuro-os self-modification engine. "
            "Propose minimal, exact search-and-replace edits to satisfy the user's goal. "
            "Return ONLY valid JSON with keys: "
            '{"summary": "<short summary>", "edits": [{"path": "<rel>", "search": "<exact existing block or empty for new file>", "replace": "<new text>", "rationale": "<why>"}]}. '
            "NEVER include API keys, tokens, personal paths, or private IP addresses."
        )
        prompt = (
            f"Goal:\n{goal}\n\n"
            + (f"Context Notes:\n{context_notes}\n\n" if context_notes else "")
            + "Target Files:\n"
            + "\n\n".join(file_sections)
        )

        res = await self.claude_bridge.escalate(
            prompt,
            memory_rows=[],
            system_prompt=system_prompt,
        )
        parsed = self._parse_json_response(res.text)
        summary = str(parsed.get("summary", ""))
        edits = [
            PatchEdit(
                path=str(item["path"]).replace("\\", "/").lstrip("./"),
                search=str(item.get("search", "")),
                replace=str(item["replace"]),
                rationale=str(item.get("rationale", "")),
            )
            for item in parsed.get("edits", [])
        ]
        return edits, summary

    def _run_test_gate(self, changed_rel_paths: Iterable[str]) -> tuple[bool, str]:
        py_proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        outputs = [f"[pytest rc={py_proc.returncode}]\n{(py_proc.stdout + py_proc.stderr).strip()}"]
        if py_proc.returncode != 0:
            return False, "\n".join(outputs)

        if any(p.startswith("kernel/") for p in changed_rel_paths):
            cargo_proc = subprocess.run(
                ["cargo", "test"],
                cwd=str(self.repo_root / "kernel"),
                capture_output=True,
                text=True,
                check=False,
            )
            outputs.append(
                f"[cargo test rc={cargo_proc.returncode}]\n{(cargo_proc.stdout + cargo_proc.stderr).strip()}"
            )
            if cargo_proc.returncode != 0:
                return False, "\n".join(outputs)

        return True, "\n".join(outputs)

    def apply_and_verify(
        self,
        goal: str,
        edits: list[PatchEdit],
        *,
        summary: str = "",
        dry_run: bool = False,
        run_tests: bool = True,
        commit: bool = True,
        push: bool = True,
        target_branch: str | None = None,
    ) -> SelfRewriteResult:
        if not edits:
            return SelfRewriteResult(
                ok=False,
                goal=goal,
                summary=summary,
                dry_run=dry_run,
                error="Claude proposed zero edits.",
            )

        # 1. Validate paths and run scrub check BEFORE touching disk.
        validated: list[tuple[str, Path, PatchEdit]] = []
        violations: list[str] = []
        for edit in edits:
            try:
                abs_path = self.validate_path(edit.path)
            except ValueError as exc:
                return SelfRewriteResult(ok=False, goal=goal, dry_run=dry_run, error=str(exc))

            for v in audit_text(edit.replace):
                violations.append(f"{edit.path}:{v}")
            norm = edit.path.replace("\\", "/").lstrip("./")
            validated.append((norm, abs_path, edit))

        if violations:
            return SelfRewriteResult(
                ok=False,
                goal=goal,
                summary=summary,
                dry_run=dry_run,
                error="Proposed edit failed sensitive-data scrub check.",
                audit_violations=violations,
            )

        # 2. Verify search blocks match target files.
        staged_contents: dict[Path, str] = {}
        originals: dict[Path, str | None] = {}
        for _norm, abs_path, edit in validated:
            if abs_path not in staged_contents:
                if abs_path.exists():
                    orig = abs_path.read_text(encoding="utf-8")
                    originals[abs_path] = orig
                    staged_contents[abs_path] = orig
                else:
                    originals[abs_path] = None
                    staged_contents[abs_path] = ""

            current = staged_contents[abs_path]
            if edit.search:
                if edit.search not in current:
                    return SelfRewriteResult(
                        ok=False,
                        goal=goal,
                        summary=summary,
                        dry_run=dry_run,
                        error=f"Search block not found in {edit.path}",
                    )
                staged_contents[abs_path] = current.replace(edit.search, edit.replace, 1)
            else:
                if originals[abs_path] is not None:
                    return SelfRewriteResult(
                        ok=False,
                        goal=goal,
                        summary=summary,
                        dry_run=dry_run,
                        error=f"Empty search block only allowed for new files ({edit.path})",
                    )
                staged_contents[abs_path] = edit.replace

        applied_files = list(dict.fromkeys(norm for norm, _, _ in validated))
        if dry_run:
            return SelfRewriteResult(
                ok=True,
                goal=goal,
                summary=summary,
                applied_files=applied_files,
                dry_run=True,
                tests_passed=False,
            )

        # 3. Write edits and run test gate with automatic rollback on failure.
        try:
            for abs_path, new_text in staged_contents.items():
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                abs_path.write_text(new_text, encoding="utf-8")

            tests_passed = True
            test_output = ""
            if run_tests:
                tests_passed, test_output = self._run_test_gate(applied_files)
                if not tests_passed:
                    self._rollback(originals)
                    return SelfRewriteResult(
                        ok=False,
                        goal=goal,
                        summary=summary,
                        applied_files=applied_files,
                        tests_passed=False,
                        test_output=test_output,
                        rolled_back=True,
                        error="Test gate failed; changes rolled back.",
                    )
        except Exception as exc:
            self._rollback(originals)
            return SelfRewriteResult(
                ok=False,
                goal=goal,
                summary=summary,
                applied_files=applied_files,
                rolled_back=True,
                error=f"Exception applying edits (rolled back): {exc}",
            )

        # 4. Commit and push via RepoSync if enabled.
        branch_name = target_branch or (
            "self/" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        )
        if not commit:
            return SelfRewriteResult(
                ok=True,
                goal=goal,
                summary=summary,
                applied_files=applied_files,
                tests_passed=tests_passed,
                test_output=test_output,
            )

        sync_res = self.repo_sync.commit_and_push(
            applied_files,
            f"self-rewrite: {summary or goal[:64]}",
            branch=branch_name,
            push=push,
        )
        if not sync_res.ok:
            return SelfRewriteResult(
                ok=False,
                goal=goal,
                summary=summary,
                applied_files=applied_files,
                tests_passed=tests_passed,
                test_output=test_output,
                branch=sync_res.branch,
                error=sync_res.message,
                audit_violations=sync_res.audit_violations,
            )

        return SelfRewriteResult(
            ok=True,
            goal=goal,
            summary=summary,
            applied_files=applied_files,
            tests_passed=tests_passed,
            test_output=test_output,
            branch=sync_res.branch,
            commit_sha=sync_res.commit_sha,
            pushed=sync_res.pushed,
        )

    @staticmethod
    def _rollback(originals: dict[Path, str | None]) -> None:
        for path, content in originals.items():
            if content is None:
                if path.exists():
                    path.unlink()
            else:
                path.write_text(content, encoding="utf-8")

    async def rewrite(
        self,
        goal: str,
        target_files: list[str],
        *,
        context_notes: str = "",
        dry_run: bool = False,
        run_tests: bool = True,
        commit: bool = True,
        push: bool = True,
        target_branch: str | None = None,
    ) -> SelfRewriteResult:
        edits, summary = await self.propose_patches(
            goal, target_files, context_notes=context_notes
        )
        return await asyncio.to_thread(
            self.apply_and_verify,
            goal,
            edits,
            summary=summary,
            dry_run=dry_run,
            run_tests=run_tests,
            commit=commit,
            push=push,
            target_branch=target_branch,
        )
