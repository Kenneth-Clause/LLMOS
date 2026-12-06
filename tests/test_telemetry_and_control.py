from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient

from runtime.app import create_app
from runtime.config import RuntimeConfig
from runtime.sensory.eyes import VisualDeltaEvent


def test_dashboard_controls_and_websocket(tmp_path: Path) -> None:
    spoken: list[str] = []

    async def fake_sink(chunk: str) -> None:
        spoken.append(chunk)

    cfg = RuntimeConfig(memory_db_path=tmp_path / "telemetry.db")
    app = create_app(cfg, enable_sensory=False, dry_tts=False, tts_sink=fake_sink)

    with TestClient(app) as client:
        # HTML dashboard
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "neuro-os" in r_ui.text
        assert "/ws/telemetry" in r_ui.text

        # Telemetry snapshot
        r_snap = client.get("/telemetry/snapshot")
        assert r_snap.status_code == 200
        snap = r_snap.json()
        assert snap["type"] == "snapshot"
        assert "gpu" in snap

        # Sensory toggles & speech
        r_tog = client.post(
            "/control/sensory",
            json={"mic_enabled": True, "camera_enabled": True, "tts_enabled": True},
        )
        assert r_tog.status_code == 200
        assert r_tog.json()["mic_enabled"] is True

        r_speak = client.post("/control/speak", json={"text": "System telemetry online."})
        assert r_speak.status_code == 200
        assert r_speak.json()["spoken_chunks"] == ["System telemetry online."]
        assert spoken == ["System telemetry online."]

        r_barge = client.post("/control/barge-in")
        assert r_barge.status_code == 200
        assert r_barge.json()["interrupted"] is True

        # Frame endpoint before and after frame update
        assert client.get("/sensory/frame.jpg").status_code == 404
        app.state.eyes._latest_frame = VisualDeltaEvent(
            delta_ratio=0.5,
            jpeg_bytes=b"\xff\xd8\xff\xe0testjpg",
            timestamp=time.time(),
        )
        r_frame = client.get("/sensory/frame.jpg")
        assert r_frame.status_code == 200
        assert r_frame.content == b"\xff\xd8\xff\xe0testjpg"

        # Memory list endpoint
        client.post(
            "/memory/events",
            json={"content": "Laptop default mic active", "salience": 0.9, "pinned": True, "as_fact": True},
        )
        r_mem = client.get("/memory/list?q=default+mic")
        assert r_mem.status_code == 200
        assert len(r_mem.json()["facts"]) == 1

        # WebSocket initial snapshot
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "snapshot"
            assert "events" in msg
