from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import IntEnum
import re

from runtime.core.claude_bridge import ClaudeBridge, EscalationResult
from runtime.core.qwen_client import QwenClient
from runtime.memory.vector_store import MemoryStore
from runtime.sensory.mouth import MouthActuator


class Gear(IntEnum):
    GEAR_1_REFLEX = 1
    GEAR_2_CLAUDE = 2


_DEEP_TASK_RE = re.compile(
    r"\b("
    r"architect(?:ure)?|refactor|implement|design|scaffold|debug|root\s*cause|"
    r"migration|schema|benchmark|kernel|cuda|vmm|patch|pull\s*request|multi-file|"
    r"ask\s+claude|escalate\s+to\s+claude"
    r")\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class RoutingDecision:
    gear: Gear
    salience: float
    reason: str
    handoff_line: str = "Routing that to Claude for deep analysis now."


@dataclass(slots=True)
class RouterOutcome:
    decision: RoutingDecision
    episode_id: int
    reflex_response: str = ""
    escalation_task: asyncio.Task[EscalationResult] | None = None
    escalation_result: EscalationResult | None = None
    memory_hits: list[int] = field(default_factory=list)


class SalienceRouter:
    """Tags incoming sensory events with salience and switches between Gear 1 (Qwen) and Gear 2 (Claude)."""

    def __init__(
        self,
        *,
        memory_store: MemoryStore,
        qwen_client: QwenClient,
        claude_bridge: ClaudeBridge,
        mouth: MouthActuator | None = None,
        use_llm_classifier: bool = False,
    ) -> None:
        self.memory_store = memory_store
        self.qwen_client = qwen_client
        self.claude_bridge = claude_bridge
        self.mouth = mouth or MouthActuator()
        self.use_llm_classifier = use_llm_classifier

    async def classify(self, text: str) -> RoutingDecision:
        cleaned = text.strip()
        if _DEEP_TASK_RE.search(cleaned):
            return RoutingDecision(
                gear=Gear.GEAR_2_CLAUDE,
                salience=0.88,
                reason="deep-engineering-heuristic",
            )

        if self.use_llm_classifier:
            try:
                salience, gear_num, reason = await self.qwen_client.classify_salience_and_gear(
                    cleaned
                )
                return RoutingDecision(
                    gear=Gear(gear_num),
                    salience=salience,
                    reason=reason,
                )
            except Exception:
                pass

        # Casual reflex banter gets moderate salience so noise decays naturally unless repeated.
        salience = 0.55 if len(cleaned.split()) >= 6 else 0.35
        return RoutingDecision(
            gear=Gear.GEAR_1_REFLEX,
            salience=salience,
            reason="reflex-banter",
        )

    async def handle_input(
        self,
        text: str,
        *,
        source: str = "ears",
        frame_jpeg: bytes | None = None,
        speak: bool = True,
        await_escalation: bool = False,
        force_gear: Gear | None = None,
    ) -> RouterOutcome:
        decision = await self.classify(text)
        if force_gear is not None and decision.gear != force_gear:
            decision = RoutingDecision(
                gear=force_gear,
                salience=max(decision.salience, 0.85 if force_gear == Gear.GEAR_2_CLAUDE else 0.55),
                reason=f"forced-gear-{int(force_gear)}",
            )
        memory_rows = self.memory_store.search(text, limit=5, min_salience=0.15)
        for row in memory_rows:
            self.memory_store.touch(row.item_type, row.item_id, salience_boost=0.04)

        episode_id = self.memory_store.add_episode(
            source=source,
            content=text,
            salience=decision.salience,
            metadata={"gear": int(decision.gear), "reason": decision.reason},
        )

        outcome = RouterOutcome(
            decision=decision,
            episode_id=episode_id,
            memory_hits=[r.item_id for r in memory_rows],
        )

        if decision.gear == Gear.GEAR_1_REFLEX:
            context_lines = "\n".join(f"- {r.content}" for r in memory_rows)
            sys_prompt = (
                "You are the neuro-os fast reflex voice assistant. Be concise and helpful."
                + (f"\nMemory context:\n{context_lines}" if context_lines else "")
            )
            reply = await self.qwen_client.chat(
                text,
                system_prompt=sys_prompt,
                image_jpeg=frame_jpeg,
                enable_thinking=False,
                reasoning_effort="low",
            )
            outcome.reflex_response = reply
            if speak and reply:
                await self.mouth.speak_text(reply)
            return outcome

        # Gear 2: speak immediate handoff line through mouth.py, then fire async Claude task.
        if speak:
            await self.mouth.speak_text(decision.handoff_line)

        task = asyncio.create_task(
            self.claude_bridge.escalate(
                text,
                memory_rows=memory_rows,
                image_jpeg=frame_jpeg,
                system_prompt=(
                    "You are Gear 2 (deep creation/architecture) for neuro-os. "
                    "Provide concrete, production-ready technical output."
                ),
            ),
            name=f"claude-escalation-{episode_id}",
        )
        outcome.escalation_task = task
        if await_escalation:
            outcome.escalation_result = await task
            self.memory_store.add_episode(
                source="claude",
                content=outcome.escalation_result.text,
                salience=0.85,
                metadata={"parent_episode_id": episode_id},
            )

        return outcome
