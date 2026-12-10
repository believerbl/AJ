"""
Pluggable AJ Runtime SDK (`AJRuntime`) for Augmented Jackdaw.

Decouples AJ from terminal stdin/stdout so it can run:
1. Embedded in Python host apps (e.g. Data Organizer) via `AJRuntime`
2. As a local HTTP service via `core/server.py`
3. In standalone CLI mode via `core/orchestrator.py` / `main.py`
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config
from core.context_manager import compress_history
from core.llm_engine import LLMEngine
from core.orchestrator import AgentState, build_graph
from core.profiles import AgentProfile, BUILTIN_PROFILES, build_system_prompt
from core.training_logger import update_interaction_outcome
from core.vram_arbiter import VRAMArbiter, get_vram_arbiter
from memory.rag_memory import ScopedMemoryManager
from tools.guardrails import audit_execution
from tools.os_control import run_os_control
from tools.registry import ToolRegistry, ToolSpec, create_default_registry
from tools.web_search import run_web_search

logger = logging.getLogger(__name__)


@dataclass
class ApprovalRequest:
    approval_id: str
    tool: str
    command: str
    risk_level: str
    reason: str


@dataclass
class TurnResult:
    status: str  # "completed" | "needs_approval" | "error"
    session_id: str
    turn_id: Optional[str] = None
    response: Optional[str] = None
    pending_approval: Optional[ApprovalRequest] = None
    tool_trace: List[dict] = field(default_factory=list)


@dataclass
class SessionContext:
    session_id: str
    profile_name: str
    messages: List[dict] = field(default_factory=list)
    rolling_summary: Optional[str] = None
    paused_state: Optional[dict] = None


class AJRuntime:
    """
    Stateful, non-blocking runtime managing sessions, pluggable profiles,
    custom domain tools, scoped RAG namespaces, and VRAM lifecycle.
    """

    def __init__(
        self,
        *,
        profile_name: str = "general",
        profile: Optional[AgentProfile] = None,
        extra_tools: Optional[List[ToolSpec]] = None,
        engine: Optional[LLMEngine] = None,
        memory_manager: Optional[ScopedMemoryManager] = None,
        arbiter: Optional[VRAMArbiter] = None,
    ) -> None:
        self.engine = engine or LLMEngine()
        self.memory_manager = memory_manager or ScopedMemoryManager()
        self.arbiter = arbiter or get_vram_arbiter()
        self.arbiter.register_inference_evictor(self.engine.close)

        self.profiles: Dict[str, AgentProfile] = dict(BUILTIN_PROFILES)
        if profile is not None:
            self.profiles[profile.name] = profile
            self.default_profile_name = profile.name
        else:
            if profile_name not in self.profiles:
                raise KeyError(f"Unknown AJ profile: {profile_name}")
            self.default_profile_name = profile_name

        self._custom_tools: Dict[str, List[ToolSpec]] = {}
        if extra_tools:
            self._custom_tools[self.default_profile_name] = list(extra_tools)

        self._sessions: Dict[str, SessionContext] = {}

    def register_profile(self, profile: AgentProfile, extra_tools: Optional[List[ToolSpec]] = None) -> None:
        self.profiles[profile.name] = profile
        if extra_tools:
            self._custom_tools[profile.name] = list(extra_tools)

    def register_tool(self, spec: ToolSpec, *, profile_name: Optional[str] = None) -> None:
        target = profile_name or self.default_profile_name
        self._custom_tools.setdefault(target, [])
        # Replace existing tool with same name cleanly
        self._custom_tools[target] = [t for t in self._custom_tools[target] if t.name != spec.name]
        self._custom_tools[target].append(spec)

    def _build_registry(self, profile: AgentProfile) -> ToolRegistry:
        ns = profile.memory_namespace
        reg = create_default_registry(
            web_search_fn=run_web_search,
            os_control_fn=run_os_control,
            save_memory_fn=lambda text: self.memory_manager.get(ns).add_memory(text),
            allow_web_search=profile.allow_web_search,
        )
        for spec in self._custom_tools.get(profile.name, []):
            reg.register(spec)
        return reg

    def get_or_create_session(self, session_id: Optional[str] = None, profile_name: Optional[str] = None) -> SessionContext:
        sid = session_id or uuid.uuid4().hex
        if sid not in self._sessions:
            self._sessions[sid] = SessionContext(
                session_id=sid,
                profile_name=profile_name or self.default_profile_name,
            )
        elif profile_name:
            self._sessions[sid].profile_name = profile_name
        return self._sessions[sid]

    def run_turn(
        self,
        user_input: str,
        *,
        session_id: Optional[str] = None,
        profile_name: Optional[str] = None,
        images: Optional[List[str]] = None,
        capture_screen: Optional[bool] = None,
    ) -> TurnResult:
        """
        Execute one user turn asynchronously-safe without blocking on terminal I/O.
        If a risky tool requires user confirmation, returns status="needs_approval".
        """
        session = self.get_or_create_session(session_id, profile_name=profile_name)
        profile = self.profiles[session.profile_name]
        registry = self._build_registry(profile)
        app = build_graph(
            engine=self.engine,
            memory_manager=self.memory_manager,
            registry=registry,
            profile=profile,
            arbiter=self.arbiter,
        )

        sys_prompt = build_system_prompt(profile, registry)
        initial_state: AgentState = {
            "messages": list(session.messages),
            "rolling_summary": session.rolling_summary,
            "user_input": user_input,
            "llm_output": None,
            "tool_result": None,
            "screen_capture": None,
            "images": list(images or []),
            "capture_screen": capture_screen,
            "memory_context": None,
            "next_action": "",
            "pending_approval": None,
            "tool_call_count": 0,
            "tool_trace": [],
            "profile_name": profile.name,
            "system_prompt": sys_prompt,
            "force_json_retry": False,
            "turn_id": uuid.uuid4().hex,
            "resume_from_tool": False,
        }

        result_state = app.invoke(initial_state, config={"recursion_limit": 16})
        return self._finalize_or_pause(session, user_input, result_state)

    def resume_approval(
        self,
        *,
        session_id: str,
        approval_id: str,
        approved: bool,
    ) -> TurnResult:
        """
        Resume a paused turn after the user/host approves or denies a pending tool action.
        """
        session = self._sessions.get(session_id)
        if not session or not session.paused_state:
            return TurnResult(
                status="error",
                session_id=session_id,
                response="No paused approval request found for this session.",
            )

        paused = session.paused_state
        pending = paused.get("pending_approval") or {}
        if pending.get("approval_id") != approval_id:
            return TurnResult(
                status="error",
                session_id=session_id,
                response=f"Approval ID mismatch (expected {pending.get('approval_id')}).",
            )

        profile = self.profiles[session.profile_name]
        registry = self._build_registry(profile)
        tool_name = pending["tool"]
        tool_input = pending["input"]
        spec = registry.get(tool_name)

        if approved and spec is not None:
            started = time.perf_counter()
            tool_output = spec.handler(tool_input)
            duration_ms = int((time.perf_counter() - started) * 1000)
            audit_execution(
                profile_name=profile.name,
                capability_mode=profile.capability_mode.value,
                tool_name=tool_name,
                tool_input=tool_input,
                decision="user_approved",
                risk_level=pending.get("risk_level", "moderate"),
                reason=pending.get("reason", ""),
            )
            trace = list(paused.get("tool_trace") or [])
            trace.append({
                "tool": tool_name,
                "input": tool_input,
                "output": tool_output,
                "approved": True,
                "duration_ms": duration_ms,
            })
        else:
            tool_output = f"User denied execution of {tool_name}: {tool_input}"
            audit_execution(
                profile_name=profile.name,
                capability_mode=profile.capability_mode.value,
                tool_name=tool_name,
                tool_input=tool_input,
                decision="user_denied",
                risk_level=pending.get("risk_level", "moderate"),
                reason=pending.get("reason", ""),
            )
            trace = list(paused.get("tool_trace") or [])
            trace.append({
                "tool": tool_name,
                "input": tool_input,
                "output": tool_output,
                "approved": False,
                "duration_ms": 0,
            })

        session.paused_state = None
        app = build_graph(
            engine=self.engine,
            memory_manager=self.memory_manager,
            registry=registry,
            profile=profile,
            arbiter=self.arbiter,
        )

        resumed_state: AgentState = {
            **paused,
            "tool_result": tool_output,
            "pending_approval": None,
            "next_action": "tool_call",
            "tool_call_count": paused.get("tool_call_count", 0) + 1,
            "tool_trace": trace,
            "resume_from_tool": True,
        }
        result_state = app.invoke(resumed_state, config={"recursion_limit": 16})
        return self._finalize_or_pause(session, paused["user_input"], result_state)

    def _finalize_or_pause(self, session: SessionContext, user_input: str, result_state: dict) -> TurnResult:
        if result_state.get("next_action") == "needs_approval" and result_state.get("pending_approval"):
            p = result_state["pending_approval"]
            session.paused_state = result_state
            return TurnResult(
                status="needs_approval",
                session_id=session.session_id,
                turn_id=result_state.get("turn_id"),
                pending_approval=ApprovalRequest(
                    approval_id=p["approval_id"],
                    tool=p["tool"],
                    command=p["input"],
                    risk_level=p.get("risk_level", "moderate"),
                    reason=p.get("reason", ""),
                ),
                tool_trace=list(result_state.get("tool_trace") or []),
            )

        reply = result_state.get("llm_output") or ""
        new_msgs = list(session.messages) + [
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": reply},
        ]
        compressed_msgs, rolling_summary = compress_history(
            new_msgs,
            existing_summary=result_state.get("rolling_summary") or session.rolling_summary,
        )
        session.messages = compressed_msgs
        session.rolling_summary = rolling_summary
        session.paused_state = None

        return TurnResult(
            status="completed",
            session_id=session.session_id,
            turn_id=result_state.get("turn_id"),
            response=reply,
            tool_trace=list(result_state.get("tool_trace") or []),
        )

    def record_feedback(
        self,
        *,
        turn_id: str,
        outcome: str,
        profile_name: Optional[str] = None,
        corrected_response: Optional[str] = None,
    ) -> bool:
        profile = self.profiles[profile_name or self.default_profile_name]
        return update_interaction_outcome(
            turn_id,
            outcome,
            domain=profile.dataset_domain,
            corrected_response=corrected_response,
        )

    def shutdown(self) -> None:
        self.arbiter.evict_inference(reason="shutdown")
