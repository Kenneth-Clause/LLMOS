from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess

from fastapi.testclient import TestClient
import httpx
import pytest

from runtime.app import create_app
from runtime.config import RuntimeConfig
from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.core.repo_sync import RepoSync, audit_text
from runtime.core.self_modify import PatchEdit, SelfModifier


def _init_temp_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "--local", "user.name", "Test-Bot"],
        cwd=str(root),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "--local", "user.email", "test@example.com"],
        cwd=str(root),
        check=True,
        capture_output=True,
    )


def test_self_modifier_rejects_forbidden_paths(tmp_path: Path) -> None:
    bridge = ClaudeBridge(ClaudeConfig(api_key="test-key"))
    mod = SelfModifier(tmp_path, bridge)
    try:
        for bad in [".env", ".git/config", "../outside.py", "data/neuro.db", "C:/Windows/win.ini"]:
            with pytest.raises(ValueError):
                mod.validate_path(bad)
        ok_path = mod.validate_path("runtime/core/router.py")
        assert ok_path == (tmp_path / "runtime" / "core" / "router.py").resolve()
    finally:
        asyncio.run(bridge.close())


def test_self_modifier_scrub_guard_blocks_sensitive_edits(tmp_path: Path) -> None:
    target = tmp_path / "runtime" / "sample.py"
    target.parent.mkdir(parents=True)
    target.write_text("VALUE = 1\n", encoding="utf-8")

    secret_token = "sk" + "-ant-fake1234567890"
    user_path = "C:" + "\\Users\\example\\secret.txt"
    assert "anthropic_key" in audit_text(secret_token)
    assert "windows_user_path" in audit_text(user_path)

    bridge = ClaudeBridge(ClaudeConfig(api_key="test-key"))
    mod = SelfModifier(tmp_path, bridge)
    try:
        res = mod.apply_and_verify(
            "bad edit",
            [PatchEdit(path="runtime/sample.py", search="VALUE = 1", replace=f'KEY = "{secret_token}"')],
            run_tests=False,
            commit=False,
        )
        assert res.ok is False
        assert res.audit_violations
        assert target.read_text(encoding="utf-8") == "VALUE = 1\n"
    finally:
        asyncio.run(bridge.close())


def test_self_modifier_rolls_back_on_failed_tests(tmp_path: Path) -> None:
    src = tmp_path / "runtime" / "calc.py"
    src.parent.mkdir(parents=True)
    src.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    test_file = tmp_path / "tests" / "test_calc.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        "import sys\nsys.path.insert(0, '.')\nfrom runtime.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    bridge = ClaudeBridge(ClaudeConfig(api_key="test-key"))
    mod = SelfModifier(tmp_path, bridge)
    try:
        res = mod.apply_and_verify(
            "break add",
            [PatchEdit(path="runtime/calc.py", search="return a + b", replace="return a - b")],
            run_tests=True,
            commit=False,
        )
        assert res.ok is False
        assert res.tests_passed is False
        assert res.rolled_back is True
        assert "return a + b" in src.read_text(encoding="utf-8")
    finally:
        asyncio.run(bridge.close())


def test_self_modifier_proposes_verifies_and_commits_on_branch(tmp_path: Path) -> None:
    _init_temp_repo(tmp_path)
    src = tmp_path / "runtime" / "calc.py"
    src.parent.mkdir(parents=True)
    src.write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")

    test_file = tmp_path / "tests" / "test_calc.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        "import sys\nsys.path.insert(0, '.')\nfrom runtime.calc import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(tmp_path), check=True, capture_output=True)

    def claude_handler(_request: httpx.Request) -> httpx.Response:
        body = {
            "summary": "Fix mul implementation",
            "edits": [
                {
                    "path": "runtime/calc.py",
                    "search": "return a + b",
                    "replace": "return a * b",
                    "rationale": "Multiply instead of add",
                }
            ],
        }
        return httpx.Response(200, json={"content": [{"type": "text", "text": json.dumps(body)}]})

    bridge = ClaudeBridge(
        ClaudeConfig(api_key="test-key"),
        transport=httpx.MockTransport(claude_handler),
    )
    mod = SelfModifier(tmp_path, bridge, RepoSync(tmp_path))
    try:
        res = asyncio.run(
            mod.rewrite(
                "Fix mul bug",
                ["runtime/calc.py"],
                dry_run=False,
                run_tests=True,
                commit=True,
                push=False,
                target_branch="self/fix-mul",
            )
        )
        assert res.ok is True
        assert res.tests_passed is True
        assert res.branch == "self/fix-mul"
        assert res.commit_sha != ""
        assert "return a * b" in src.read_text(encoding="utf-8")
    finally:
        asyncio.run(bridge.close())


def test_repo_status_and_dry_run_endpoint(tmp_path: Path) -> None:
    cfg = RuntimeConfig(memory_db_path=tmp_path / "rw.db")
    app = create_app(cfg, enable_sensory=False, dry_tts=True)

    def claude_handler(_request: httpx.Request) -> httpx.Response:
        body = {
            "summary": "No-op docstring polish",
            "edits": [
                {
                    "path": "runtime/config.py",
                    "search": "class RuntimeConfig:",
                    "replace": "class RuntimeConfig:",
                    "rationale": "Verified dry-run match",
                }
            ],
        }
        return httpx.Response(200, json={"content": [{"type": "text", "text": json.dumps(body)}]})

    with TestClient(app) as client:
        # Inject mock transport on the app's ClaudeBridge
        app.state.self_modifier.claude_bridge._client = httpx.AsyncClient(
            transport=httpx.MockTransport(claude_handler)
        )
        r_status = client.get("/repo/status")
        assert r_status.status_code == 200
        assert "is_git_repo" in r_status.json()

        r_rw = client.post(
            "/self/rewrite",
            json={
                "goal": "Check dry run patch",
                "target_files": ["runtime/config.py"],
                "dry_run": True,
            },
        )
        assert r_rw.status_code == 200
        data = r_rw.json()
        assert data["ok"] is True
        assert data["dry_run"] is True
        assert data["applied_files"] == ["runtime/config.py"]
