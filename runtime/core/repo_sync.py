from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
from typing import Iterable

_DEFAULT_SENSITIVE_REGEXES: tuple[tuple[str, str], ...] = (
    ("anthropic_key", r"sk" r"-ant-[A-Za-z0-9_-]{8,}"),
    ("github_token", r"gh" r"[opsu]_[A-Za-z0-9]{10,}"),
    ("github_pat", r"github" r"_pat_[A-Za-z0-9_]{10,}"),
    ("private_key_block", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ("windows_user_path", r"[A-Za-z]:[/\\]" r"Users[/\\][^\s\"'`;]+"),
    ("lan_ip", r"\b192\." r"168\.\d{1,3}\.\d{1,3}\b"),
    ("tailnet_host", r"\b[a-zA-Z0-9-]+\.ts\." r"net\b"),
    ("dyndns_host", r"\b[a-zA-Z0-9-]+\.duck" r"dns\.org\b"),
)


def _compiled_patterns() -> list[tuple[str, re.Pattern[str]]]:
    patterns = [(name, re.compile(expr)) for name, expr in _DEFAULT_SENSITIVE_REGEXES]
    extra = os.getenv("SCRUB_EXTRA_PATTERNS", "").strip()
    if extra:
        for idx, raw in enumerate(extra.split(",")):
            expr = raw.strip()
            if expr:
                patterns.append((f"custom_{idx}", re.compile(expr)))
    return patterns


def audit_text(text: str) -> list[str]:
    """Returns human-readable violation labels if text contains sensitive data."""
    violations: list[str] = []
    for name, pattern in _compiled_patterns():
        if pattern.search(text):
            violations.append(name)
    return violations


def audit_paths(repo_root: Path, rel_paths: Iterable[str]) -> list[str]:
    """Scans relative files inside repo_root and returns '<path>:<violation>' findings."""
    findings: list[str] = []
    for rel in rel_paths:
        target = (repo_root / rel).resolve()
        if not target.is_file():
            continue
        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for violation in audit_text(content):
            findings.append(f"{rel}:{violation}")
    return findings


@dataclass(slots=True)
class SyncResult:
    ok: bool
    action: str
    branch: str = ""
    commit_sha: str = ""
    pushed: bool = False
    message: str = ""
    audit_violations: list[str] = field(default_factory=list)


class RepoSync:
    """Git-backed repository cross-sync and pre-commit scrub guard."""

    def __init__(self, repo_root: str | Path) -> None:
        self.repo_root = Path(repo_root).resolve()

    def _run_git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            check=False,
        )

    def _is_git_repo(self) -> bool:
        proc = self._run_git("rev-parse", "--is-inside-work-tree")
        return proc.returncode == 0 and proc.stdout.strip() == "true"

    def status(self) -> dict[str, object]:
        if not self._is_git_repo():
            return {"is_git_repo": False}

        branch = self._run_git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        head_sha = self._run_git("rev-parse", "--short", "HEAD").stdout.strip()
        remote_url = self._run_git("remote", "get-url", "origin").stdout.strip()
        user_name = self._run_git("config", "--get", "user.name").stdout.strip()
        user_email = self._run_git("config", "--get", "user.email").stdout.strip()

        porcelain = self._run_git("status", "--porcelain").stdout.splitlines()
        dirty_files = [line[3:].strip() for line in porcelain if line.strip()]

        ahead = 0
        behind = 0
        counts = self._run_git("rev-list", "--left-right", "--count", f"origin/{branch}...HEAD")
        if counts.returncode == 0:
            parts = counts.stdout.strip().split()
            if len(parts) == 2:
                behind, ahead = int(parts[0]), int(parts[1])

        branches_out = self._run_git("branch", "-a", "--list", "*self/*").stdout.splitlines()
        self_branches = [b.lstrip("* ").strip() for b in branches_out if b.strip()]

        return {
            "is_git_repo": True,
            "branch": branch,
            "head_sha": head_sha,
            "dirty_files": dirty_files,
            "ahead": ahead,
            "behind": behind,
            "remote_url": remote_url,
            "user_name": user_name,
            "user_email": user_email,
            "self_branches": self_branches,
        }

    def pull(self, *, remote: str = "origin", branch: str = "main") -> SyncResult:
        if not self._is_git_repo():
            return SyncResult(ok=False, action="pull", message="Not a git repository")

        st = self.status()
        if st.get("dirty_files"):
            return SyncResult(
                ok=False,
                action="pull",
                branch=str(st.get("branch", "")),
                message="Working tree has uncommitted changes; commit or discard before pull.",
            )

        fetch = self._run_git("fetch", remote, branch)
        if fetch.returncode != 0:
            return SyncResult(
                ok=False,
                action="pull",
                branch=branch,
                message=(fetch.stderr or fetch.stdout).strip() or "git fetch failed",
            )

        ff = self._run_git("pull", "--ff-only", remote, branch)
        if ff.returncode != 0:
            return SyncResult(
                ok=False,
                action="pull",
                branch=branch,
                message=(ff.stderr or ff.stdout).strip() or "git pull --ff-only failed",
            )

        head_sha = self._run_git("rev-parse", "--short", "HEAD").stdout.strip()
        return SyncResult(
            ok=True,
            action="pull",
            branch=branch,
            commit_sha=head_sha,
            message=(ff.stdout or "Up to date").strip(),
        )

    def commit_and_push(
        self,
        rel_paths: Iterable[str],
        message: str,
        *,
        branch: str | None = None,
        push: bool = True,
        remote: str = "origin",
    ) -> SyncResult:
        if not self._is_git_repo():
            return SyncResult(ok=False, action="commit", message="Not a git repository")

        paths = list(dict.fromkeys(rel_paths))
        if not paths:
            return SyncResult(ok=False, action="commit", message="No files specified to commit")

        violations = audit_paths(self.repo_root, paths)
        if violations:
            return SyncResult(
                ok=False,
                action="audit",
                message="Aborted commit: sensitive pattern detected",
                audit_violations=violations,
            )

        user_name = self._run_git("config", "--get", "user.name").stdout.strip()
        user_email = self._run_git("config", "--get", "user.email").stdout.strip()
        if not user_name or not user_email:
            return SyncResult(
                ok=False,
                action="commit",
                message="git user.name / user.email must be configured before committing",
            )

        current_branch = self._run_git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        target_branch = branch or current_branch
        if target_branch != current_branch:
            checkout = self._run_git("checkout", "-B", target_branch)
            if checkout.returncode != 0:
                return SyncResult(
                    ok=False,
                    action="checkout",
                    branch=target_branch,
                    message=(checkout.stderr or checkout.stdout).strip(),
                )

        add = self._run_git("add", "--", *paths)
        if add.returncode != 0:
            return SyncResult(
                ok=False,
                action="add",
                branch=target_branch,
                message=(add.stderr or add.stdout).strip(),
            )

        commit = self._run_git("commit", "-m", message)
        if commit.returncode != 0:
            return SyncResult(
                ok=False,
                action="commit",
                branch=target_branch,
                message=(commit.stderr or commit.stdout).strip(),
            )

        head_sha = self._run_git("rev-parse", "--short", "HEAD").stdout.strip()
        pushed = False
        push_msg = "Committed locally"

        if push:
            push_proc = self._run_git("push", "-u", remote, target_branch)
            if push_proc.returncode != 0:
                return SyncResult(
                    ok=False,
                    action="push",
                    branch=target_branch,
                    commit_sha=head_sha,
                    pushed=False,
                    message=(push_proc.stderr or push_proc.stdout).strip() or "git push failed",
                )
            pushed = True
            push_msg = f"Committed {head_sha} and pushed to {remote}/{target_branch}"

        return SyncResult(
            ok=True,
            action="commit_and_push" if pushed else "commit",
            branch=target_branch,
            commit_sha=head_sha,
            pushed=pushed,
            message=push_msg,
        )
