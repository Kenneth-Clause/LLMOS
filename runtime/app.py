from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import ctypes
from dataclasses import asdict
from pathlib import Path
import sys
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import httpx
from pydantic import BaseModel

from runtime.config import RuntimeConfig
from runtime.core.budget import BudgetConfig, BudgetExceededError, SpendTracker
from runtime.core.claude_bridge import ClaudeBridge, ClaudeConfig
from runtime.core.qwen_client import QwenClient, QwenConfig
from runtime.core.repo_sync import RepoSync
from runtime.core.router import Gear, SalienceRouter
from runtime.core.self_modify import SelfModifier
from runtime.memory.decay_daemon import DecayConfig, DecayDaemon
from runtime.memory.vector_store import MemoryRecord, MemoryStore
from runtime.sensory.ears import EarsConfig, EarsSensor, TranscriptEvent
from runtime.sensory.eyes import (
    EyesConfig,
    EyesSensor,
    VisualDeltaEvent,
    check_frame_integrity,
    open_camera_capture,
)
from runtime.sensory.mouth import MouthActuator, TtsSink, make_system_tts_sink
from runtime.telemetry import TelemetryHub

_DASHBOARD_PATH = Path(__file__).with_name("ui") / "dashboard.html"


class MemoryEventIn(BaseModel):
    source: str = "synthetic"
    content: str
    salience: float = 0.5
    pinned: bool = False
    as_fact: bool = False
    key: str | None = None


class ReflexIn(BaseModel):
    text: str
    source: str = "api"
    speak: bool = False
    attach_frame: bool = True
    force_gear: int | None = None
    await_escalation: bool = True


class SleepIn(BaseModel):
    lookback_hours: float = 24.0
    min_salience: float = 0.6
    dry_run: bool = True


class SpeakIn(BaseModel):
    text: str


class SensoryControlIn(BaseModel):
    mic_enabled: bool | None = None
    camera_enabled: bool | None = None
    tts_enabled: bool | None = None
    keep_display_awake: bool | None = None


class RepoSyncIn(BaseModel):
    action: str = "pull"
    branch: str = "main"


class SelfRewriteIn(BaseModel):
    goal: str
    target_files: list[str]
    context_notes: str = ""
    dry_run: bool = True
    run_tests: bool = True
    commit: bool = True
    push: bool = True
    branch: str | None = None


class BudgetLimitsIn(BaseModel):
    daily_limit_usd: float | None = None
    monthly_limit_usd: float | None = None


def _record_to_dict(rec: MemoryRecord) -> dict[str, Any]:
    return {
        "item_type": rec.item_type,
        "item_id": rec.item_id,
        "key": rec.key,
        "category": rec.category,
        "source": rec.source,
        "content": rec.content,
        "salience": round(rec.salience, 4),
        "pinned": rec.pinned,
        "access_count": rec.access_count,
        "last_accessed": rec.last_accessed,
        "score": round(rec.score, 4),
    }


def _set_windows_keep_awake(enable: bool, *, keep_display: bool = True) -> None:
    """Prevents Windows monitor/system sleep from suspending the webcam/USB audio."""
    if sys.platform != "win32":
        return
    try:
        es_continuous = 0x80000000
        es_system_required = 0x00000001
        es_display_required = 0x00000002
        flags = es_continuous
        if enable:
            flags |= es_system_required
            if keep_display:
                flags |= es_display_required
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _capture_camera_jpeg_sync(camera_index: int) -> bytes | None:
    try:
        import cv2  # type: ignore

        cap = open_camera_capture(camera_index)
        if not cap.isOpened():
            return None
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            if not check_frame_integrity(frame).ok:
                return None
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            return buf.tobytes() if ok_enc else None
        finally:
            cap.release()
    except Exception:
        return None


def create_app(
    config: RuntimeConfig | None = None,
    *,
    enable_sensory: bool = False,
    dry_tts: bool = False,
    camera_index: int = 0,
    poll_fps: float = 2.0,
    tts_sink: TtsSink | None = None,
) -> FastAPI:
    cfg = config or RuntimeConfig.from_env()
    store = MemoryStore(cfg.memory_db_path)
    decay = DecayDaemon(
        store,
        DecayConfig(
            interval_sec=cfg.decay_interval_sec,
            decay_rate=cfg.decay_rate,
            purge_threshold=cfg.purge_threshold,
        ),
    )
    qwen = QwenClient(QwenConfig(base_url=cfg.qwen_base_url, model=cfg.qwen_model))
    budget = SpendTracker(
        store,
        BudgetConfig(
            daily_limit_usd=cfg.claude_daily_budget_usd,
            monthly_limit_usd=cfg.claude_monthly_budget_usd,
            input_cost_per_1m=cfg.claude_input_usd_per_1m,
            output_cost_per_1m=cfg.claude_output_usd_per_1m,
        ),
    )
    claude = ClaudeBridge(
        ClaudeConfig(api_key=cfg.anthropic_api_key, model=cfg.claude_model),
        budget_tracker=budget,
    )
    repo_root = Path.cwd()
    repo_sync = RepoSync(repo_root)
    self_modifier = SelfModifier(repo_root, claude, repo_sync)
    telemetry = TelemetryHub(poll_interval_sec=1.0)
    barge_in_event = asyncio.Event()

    sensory_state: dict[str, Any] = {
        "mic_enabled": enable_sensory,
        "camera_enabled": enable_sensory,
        "tts_enabled": not dry_tts,
        "keep_display_awake": enable_sensory,
        "camera_index": camera_index,
        "poll_fps": poll_fps,
        "live_sensory_loop": enable_sensory,
    }

    base_sink = tts_sink if tts_sink is not None else (None if dry_tts else make_system_tts_sink())

    async def gated_sink(chunk: str) -> None:
        if not sensory_state["tts_enabled"] or base_sink is None:
            return
        await base_sink(chunk)

    mouth = MouthActuator(barge_in_event=barge_in_event, tts_sink=gated_sink)
    ears = EarsSensor(
        EarsConfig.from_env(),
        barge_in_event=barge_in_event,
        on_speech_start=lambda: telemetry.emit("ears.vad", "Speech onset detected (barge-in)"),
    )
    eyes = EyesSensor(
        EyesConfig(
            camera_index=camera_index,
            poll_fps=poll_fps,
            min_delta_ratio=0.05,
            min_emit_interval_sec=1.5,
        ),
        on_delta=lambda ev: _on_visual_delta(ev),
    )

    async def _on_visual_delta(ev: VisualDeltaEvent) -> None:
        telemetry.emit(
            "eyes.delta",
            f"Visual delta {ev.delta_ratio:.1%} ({len(ev.jpeg_bytes)} bytes)",
            {"delta_ratio": round(ev.delta_ratio, 4)},
        )

    router = SalienceRouter(
        memory_store=store,
        qwen_client=qwen,
        claude_bridge=claude,
        mouth=mouth,
    )

    async def _check_qwen_health() -> bool:
        try:
            async with httpx.AsyncClient(timeout=1.5) as probe:
                resp = await probe.get(f"{cfg.qwen_base_url.rstrip('/')}/health")
                return resp.status_code == 200
        except Exception:
            return False

    def _fresh_frame_jpeg() -> bytes | None:
        frame = eyes.latest_frame
        if frame is None:
            return None
        if (time.time() - frame.timestamp) <= 30.0:
            return frame.jpeg_bytes
        return None

    async def _transcript_loop() -> None:
        while True:
            event: TranscriptEvent = await ears.queue.get()
            if not sensory_state["mic_enabled"]:
                continue
            telemetry.emit("ears.transcript", event.text, {"confidence": round(event.confidence, 3)})
            try:
                outcome = await router.handle_input(
                    event.text,
                    source="ears",
                    frame_jpeg=_fresh_frame_jpeg(),
                    speak=sensory_state["tts_enabled"],
                    await_escalation=True,
                )
                telemetry.emit(
                    "router.outcome",
                    f"Gear {int(outcome.decision.gear)} ({outcome.decision.reason})",
                    {
                        "gear": int(outcome.decision.gear),
                        "salience": outcome.decision.salience,
                        "reply": outcome.escalation_result.text
                        if outcome.escalation_result
                        else outcome.reflex_response,
                    },
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                telemetry.emit("router.error", str(exc))

    async def _supervised_camera() -> None:
        while True:
            if not sensory_state["camera_enabled"]:
                await asyncio.sleep(0.5)
                continue
            try:
                await eyes.run_camera()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                telemetry.emit("eyes.error", f"Camera loop error: {exc}")
                await asyncio.sleep(2.0)

    async def _supervised_mic() -> None:
        while True:
            if not sensory_state["mic_enabled"]:
                await asyncio.sleep(0.5)
                continue
            try:
                await ears.run_microphone()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                telemetry.emit("ears.error", f"Microphone loop error: {exc}")
                await asyncio.sleep(2.0)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await decay.start()
        await telemetry.start()
        telemetry.emit("runtime.start", "neuro-os runtime online", {"sensory": enable_sensory})
        sensory_tasks: list[asyncio.Task[None]] = []
        if enable_sensory:
            _set_windows_keep_awake(True, keep_display=bool(sensory_state["keep_display_awake"]))
            sensory_tasks.append(asyncio.create_task(_transcript_loop(), name="transcript-loop"))
            sensory_tasks.append(asyncio.create_task(_supervised_camera(), name="camera-loop"))
            sensory_tasks.append(asyncio.create_task(_supervised_mic(), name="mic-loop"))
        try:
            yield
        finally:
            _set_windows_keep_awake(False)
            ears.stop()
            eyes.stop()
            for task in sensory_tasks:
                task.cancel()
            if sensory_tasks:
                await asyncio.gather(*sensory_tasks, return_exceptions=True)
            await telemetry.stop()
            await decay.stop()
            await qwen.close()
            await claude.close()
            store.close()

    app = FastAPI(title="neuro-os runtime", version="0.2.0", lifespan=lifespan)
    app.state.config = cfg
    app.state.store = store
    app.state.decay = decay
    app.state.router = router
    app.state.budget = budget
    app.state.repo_sync = repo_sync
    app.state.self_modifier = self_modifier
    app.state.telemetry = telemetry
    app.state.ears = ears
    app.state.eyes = eyes
    app.state.mouth = mouth
    app.state.sensory_state = sensory_state

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "qwen_healthy": await _check_qwen_health(),
            "gpu": telemetry.latest_gpu.to_dict(),
            "audio": telemetry.audio_info(),
            "sensory": sensory_state,
            "memory": store.stats(),
            "budget": budget.status(),
        }

    @app.get("/telemetry/snapshot")
    async def telemetry_snapshot() -> dict[str, Any]:
        snap = telemetry.snapshot(
            memory_stats=store.stats(),
            sensory_state=sensory_state,
            qwen_healthy=await _check_qwen_health(),
        )
        snap["budget"] = budget.status()
        return snap

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        sub = telemetry.subscribe()
        try:
            snap = telemetry.snapshot(
                memory_stats=store.stats(),
                sensory_state=sensory_state,
                qwen_healthy=await _check_qwen_health(),
            )
            snap["budget"] = budget.status()
            await websocket.send_json(snap)
            while True:
                msg = await sub.get()
                await websocket.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            telemetry.unsubscribe(sub)

    @app.get("/sensory/frame.jpg")
    async def get_latest_frame() -> Response:
        frame = eyes.latest_frame
        if frame is None or not frame.jpeg_bytes:
            raise HTTPException(status_code=404, detail="no frame captured yet")
        return Response(content=frame.jpeg_bytes, media_type="image/jpeg")

    @app.post("/sensory/snapshot")
    async def capture_snapshot() -> dict[str, Any]:
        jpeg = await asyncio.to_thread(_capture_camera_jpeg_sync, camera_index)
        if not jpeg:
            raise HTTPException(status_code=503, detail="camera capture failed")
        ev = VisualDeltaEvent(delta_ratio=1.0, jpeg_bytes=jpeg, timestamp=time.time())
        eyes._latest_frame = ev
        telemetry.emit("eyes.snapshot", f"Captured frame ({len(jpeg)} bytes)")
        return {"captured": True, "bytes": len(jpeg), "timestamp": ev.timestamp}

    @app.post("/control/barge-in")
    async def control_barge_in() -> dict[str, Any]:
        mouth.interrupt()
        telemetry.emit("mouth.barge_in", "Manual barge-in interrupt triggered")
        return {"interrupted": True}

    @app.post("/control/speak")
    async def control_speak(body: SpeakIn) -> dict[str, Any]:
        telemetry.emit("mouth.speak", body.text)
        res = await mouth.speak_text(body.text)
        return {"spoken_chunks": res.spoken_chunks, "interrupted": res.interrupted}

    @app.post("/control/sensory")
    async def control_sensory(body: SensoryControlIn) -> dict[str, Any]:
        if body.mic_enabled is not None:
            sensory_state["mic_enabled"] = body.mic_enabled
        if body.camera_enabled is not None:
            sensory_state["camera_enabled"] = body.camera_enabled
        if body.tts_enabled is not None:
            sensory_state["tts_enabled"] = body.tts_enabled
        if body.keep_display_awake is not None:
            sensory_state["keep_display_awake"] = body.keep_display_awake
            _set_windows_keep_awake(enable_sensory, keep_display=body.keep_display_awake)
        telemetry.emit("sensory.toggle", "Updated sensory controls", dict(sensory_state))
        return dict(sensory_state)

    @app.get("/memory/stats")
    async def memory_stats() -> dict[str, Any]:
        return store.stats()

    @app.get("/memory/list")
    async def memory_list(q: str = "", limit: int = 30) -> dict[str, Any]:
        if q.strip():
            hits = store.search(q, limit=limit)
            return {
                "query": q,
                "stats": store.stats(),
                "facts": [_record_to_dict(r) for r in hits if r.item_type == "fact"],
                "episodes": [_record_to_dict(r) for r in hits if r.item_type == "episode"],
            }
        recs = store.list_records(limit=limit)
        return {
            "query": "",
            "stats": store.stats(),
            "facts": [_record_to_dict(r) for r in recs["facts"]],
            "episodes": [_record_to_dict(r) for r in recs["episodes"]],
        }

    @app.post("/memory/events")
    async def add_memory_event(body: MemoryEventIn) -> dict[str, Any]:
        if body.as_fact:
            fact_key = body.key or f"fact:{abs(hash(body.content))}"
            row_id = store.add_fact(
                fact_key,
                body.content,
                salience=body.salience,
                pinned=body.pinned,
            )
            telemetry.emit("memory.fact", f"Pinned={body.pinned}: {body.content[:80]}")
            return {"item_type": "fact", "id": row_id}
        row_id = store.add_episode(
            body.source,
            body.content,
            salience=body.salience,
            pinned=body.pinned,
        )
        telemetry.emit("memory.episode", body.content[:80])
        return {"item_type": "episode", "id": row_id}

    @app.post("/memory/decay")
    async def trigger_decay() -> dict[str, int]:
        report = decay.run_once()
        data = asdict(report)
        telemetry.emit("memory.decay", f"Purged {report.purged_episodes} ep / {report.purged_facts} facts", data)
        return data

    @app.post("/reflex")
    async def run_reflex(body: ReflexIn) -> dict[str, Any]:
        frame = _fresh_frame_jpeg() if body.attach_frame else None
        forced = Gear(body.force_gear) if body.force_gear in (1, 2) else None
        try:
            outcome = await router.handle_input(
                body.text,
                source=body.source,
                frame_jpeg=frame,
                speak=body.speak,
                await_escalation=body.await_escalation,
                force_gear=forced,
            )
        except BudgetExceededError as exc:
            telemetry.emit("budget.blocked", str(exc), exc.status)
            raise HTTPException(status_code=402, detail={"error": str(exc), "budget": exc.status})
        reply_text = (
            outcome.escalation_result.text
            if outcome.escalation_result
            else outcome.reflex_response
        )
        telemetry.emit(
            "router.outcome",
            f"Gear {int(outcome.decision.gear)} ({outcome.decision.reason}): {reply_text[:100]}",
        )
        return {
            "gear": int(outcome.decision.gear),
            "salience": outcome.decision.salience,
            "reason": outcome.decision.reason,
            "episode_id": outcome.episode_id,
            "reflex_response": outcome.reflex_response,
            "escalation_response": (
                outcome.escalation_result.text if outcome.escalation_result else None
            ),
            "budget": budget.status(),
        }

    @app.post("/sleep")
    async def run_sleep(body: SleepIn) -> dict[str, Any]:
        try:
            report = await claude.run_sleep_consolidation(
                store,
                lookback_hours=body.lookback_hours,
                min_salience=body.min_salience,
                dry_run=body.dry_run,
            )
        except BudgetExceededError as exc:
            telemetry.emit("budget.blocked", str(exc), exc.status)
            raise HTTPException(status_code=402, detail={"error": str(exc), "budget": exc.status})
        telemetry.emit("sleep.run", report.summary or "Sleep job finished")
        return {
            "episodes_reviewed": report.episodes_reviewed,
            "facts_upserted": report.facts_upserted,
            "facts_deleted": report.facts_deleted,
            "recurring_errors": report.recurring_errors,
            "script_patches": report.script_patches,
            "summary": report.summary,
            "dry_run": report.dry_run,
        }

    @app.get("/repo/status")
    async def repo_status() -> dict[str, Any]:
        return repo_sync.status()

    @app.post("/repo/sync")
    async def run_repo_sync(body: RepoSyncIn) -> dict[str, Any]:
        if body.action == "status":
            return repo_sync.status()
        res = await asyncio.to_thread(repo_sync.pull, branch=body.branch)
        telemetry.emit("repo.sync", f"{res.action}: {res.message}", asdict(res))
        return asdict(res)

    @app.get("/budget/status")
    async def budget_status() -> dict[str, Any]:
        return budget.status()

    @app.post("/budget/limits")
    async def update_budget_limits(body: BudgetLimitsIn) -> dict[str, Any]:
        st = budget.update_limits(
            daily_limit_usd=body.daily_limit_usd,
            monthly_limit_usd=body.monthly_limit_usd,
        )
        telemetry.emit(
            "budget.limits",
            f"Updated caps: ${st['daily_limit_usd']:.2f}/day, ${st['monthly_limit_usd']:.2f}/30d",
            st,
        )
        return st

    @app.post("/self/rewrite")
    async def run_self_rewrite(body: SelfRewriteIn) -> dict[str, Any]:
        try:
            res = await self_modifier.rewrite(
                body.goal,
                body.target_files,
                context_notes=body.context_notes,
                dry_run=body.dry_run,
                run_tests=body.run_tests,
                commit=body.commit,
                push=body.push,
                target_branch=body.branch,
            )
        except BudgetExceededError as exc:
            telemetry.emit("budget.blocked", str(exc), exc.status)
            raise HTTPException(status_code=402, detail={"error": str(exc), "budget": exc.status})
        telemetry.emit(
            "self.rewrite",
            f"ok={res.ok} dry_run={res.dry_run} files={res.applied_files} branch={res.branch}",
            asdict(res),
        )
        if res.ok and not res.dry_run:
            store.add_episode(
                "self_modify",
                f"Self-rewrite ({res.branch} {res.commit_sha}): {res.summary or body.goal}",
                salience=0.92,
                metadata={"files": res.applied_files, "pushed": res.pushed},
            )
        return asdict(res)

    return app
