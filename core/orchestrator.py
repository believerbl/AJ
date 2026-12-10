"""
LangGraph ReAct Orchestrator for Augmented Jackdaw (AJ).

Refactored to be completely decoupled from terminal stdin/stdout I/O:
- Uses ToolRegistry + CapabilityMode + AgentProfile for pluggable tools & memory.
- Uses VRAMArbiter + LLMEngine.ensure_loaded() for 4 GB VRAM safety & LoRA hot-reload.
- Uses demand-driven multimodal vision + context compression + GBNF JSON retry.
- Interrupts cleanly on `needs_approval` instead of blocking on `input()`, returning
  structured `pending_approval` state for AJRuntime / FastAPI / CLI adapters.
"""

from __future__ import annotations

import json
import logging
import operator
import re
import time
import uuid
from typing import Annotated, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

import config
from core.context_manager import compress_history
from core.llm_engine import LLMEngine, SYSTEM_PROMPT
from core.profiles import AgentProfile, BUILTIN_PROFILES, build_system_prompt
from core.training_logger import log_interaction
from core.vram_arbiter import VRAMArbiter, get_vram_arbiter
from memory.rag_memory import RAGMemory, ScopedMemoryManager
from sensory.vision import VisionPipeline
from tools.guardrails import CapabilityMode, audit_execution
from tools.os_control import run_os_control
from tools.registry import ToolRegistry, create_default_registry
from tools.web_search import run_web_search

logger = logging.getLogger(__name__)

# Singletons retained for backward compatibility & shared resource reuse
_engine = LLMEngine()
_memory_manager = ScopedMemoryManager()
_memory = _memory_manager.get(config.DEFAULT_MEMORY_NAMESPACE)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[List[dict], operator.add]
    rolling_summary: Optional[str]
    user_input: str
    llm_output: Optional[str]
    tool_result: Optional[str]
    screen_capture: Optional[str]
    images: List[str]
    capture_screen: Optional[bool]
    memory_context: Optional[str]
    next_action: str                    # "tool_call" | "respond" | "needs_approval"
    pending_approval: Optional[dict]    # structured approval payload for non-blocking pause
    tool_call_count: int
    tool_trace: List[dict]
    profile_name: str
    system_prompt: Optional[str]
    force_json_retry: bool
    turn_id: Optional[str]
    resume_from_tool: bool              # when True, skip vision/memory and go straight to llm_node


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def extract_json(text: str) -> str:
    """
    Extracts the FIRST valid balanced JSON object from LLM output.
    Strips markdown fences and walks character-by-character from the first {.
    """
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    text = text.strip()

    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except Exception:
                    start = text.find("{", i + 1)
                    if start == -1:
                        return text
                    depth = 0
                    in_string = False
                    escape = False
                    continue
    return text


def _build_default_registry(memory_mgr: ScopedMemoryManager, namespace: str) -> ToolRegistry:
    return create_default_registry(
        web_search_fn=run_web_search,
        os_control_fn=run_os_control,
        save_memory_fn=lambda text: memory_mgr.get(namespace).add_memory(text),
        allow_web_search=True,
    )


# ---------------------------------------------------------------------------
# Graph Factory
# ---------------------------------------------------------------------------

def build_graph(
    *,
    engine: Optional[LLMEngine] = None,
    memory_manager: Optional[ScopedMemoryManager] = None,
    registry: Optional[ToolRegistry] = None,
    profile: Optional[AgentProfile] = None,
    arbiter: Optional[VRAMArbiter] = None,
):
    active_engine = engine or _engine
    active_mem_mgr = memory_manager or _memory_manager
    active_profile = profile or BUILTIN_PROFILES["general"]
    active_registry = registry or _build_default_registry(active_mem_mgr, active_profile.memory_namespace)
    active_arbiter = arbiter or get_vram_arbiter()

    # Register inference eviction callback on the shared arbiter
    active_arbiter.register_inference_evictor(active_engine.close)

    def entry_router(state: AgentState) -> str:
        if state.get("resume_from_tool"):
            return "llm_node"
        return "vision_node"

    def vision_node(state: AgentState) -> dict:
        if not active_profile.vision_on_demand and not state.get("images"):
            return {"screen_capture": None, "images": list(state.get("images") or [])}

        try:
            pipeline = VisionPipeline()
            collected = pipeline.collect_images(
                user_input=state["user_input"],
                capture_screen=state.get("capture_screen"),
                image_paths=state.get("images") or [],
            )
            screen_uri = collected[0] if collected and state.get("capture_screen") else None
            return {"screen_capture": screen_uri, "images": collected}
        except Exception as e:
            logger.warning(f"[vision_node] image capture failed: {e}")
            return {"screen_capture": None, "images": list(state.get("images") or [])}

    def memory_node(state: AgentState) -> dict:
        store = active_mem_mgr.get(active_profile.memory_namespace)
        context = store.query_memory(state["user_input"])
        return {"memory_context": context}

    def llm_node(state: AgentState) -> dict:
        domain = active_profile.resolved_adapter_domain()
        if not active_arbiter.acquire_inference(domain=domain):
            return {
                "llm_output": "Busy: GPU VRAM is currently held by background training. Please retry shortly.",
                "next_action": "respond",
            }

        if not active_engine.ensure_loaded(domain=domain):
            return {
                "llm_output": "Error: LLM model could not be loaded. Check model path and llama-cpp-python install.",
                "next_action": "respond",
            }
        active_arbiter.touch_inference(domain=domain)

        sys_prompt = state.get("system_prompt") or build_system_prompt(active_profile, active_registry)
        images = state.get("images") or []

        prompt = active_engine.build_prompt(
            user_input=state["user_input"],
            messages=state["messages"],
            memory_context=state.get("memory_context"),
            tool_result=state.get("tool_result"),
            tool_call_count=state.get("tool_call_count", 0),
            system_prompt=sys_prompt,
            rolling_summary=state.get("rolling_summary"),
            image_count=len(images),
        )

        use_force_json = bool(state.get("force_json_retry", False))
        preset = "classification" if use_force_json else active_profile.decoding_preset
        raw = active_engine.generate(
            prompt,
            preset=preset,
            force_json=use_force_json,
            images=images if images else None,
        )

        cleaned = extract_json(raw)
        is_tool_call = cleaned.startswith("{") and '"tool"' in cleaned

        tool_call_count = state.get("tool_call_count", 0)
        if is_tool_call and tool_call_count >= 3:
            logger.info(f"[TOOL BUDGET] Maximum tool calls reached ({tool_call_count}/3). Forcing final answer.")
            is_tool_call = False
            last_result = state.get("tool_result")
            if last_result:
                cleaned = f"Here is the result from the tool execution:\n\n{last_result}"

        return {
            "llm_output": cleaned,
            "next_action": "tool_call" if is_tool_call else "respond",
            "force_json_retry": False,
            "resume_from_tool": False,
        }

    def tool_node(state: AgentState) -> dict:
        raw = state["llm_output"] or ""
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("[tool_node] JSON parse failed - retrying with GBNF JSON enforcement")
            return {
                "tool_result": (
                    "Error: your last response was not valid JSON. "
                    'Output ONLY a raw JSON object with no backticks, e.g. {"tool": "...", "input": "..."}'
                ),
                "next_action": "tool_call",
                "pending_approval": None,
                "force_json_retry": True,
            }

        tool_name = str(payload.get("tool", "")).strip()
        raw_input = payload.get("input", "")
        tool_input = json.dumps(raw_input, ensure_ascii=False) if isinstance(raw_input, (dict, list)) else str(raw_input).strip()

        spec = active_registry.get(tool_name)
        allowed_names = active_registry.names_for_mode(active_profile.capability_mode)
        if spec is None or tool_name not in allowed_names:
            audit_execution(
                profile_name=active_profile.name,
                capability_mode=active_profile.capability_mode.value,
                tool_name=tool_name or "unknown",
                tool_input=tool_input,
                decision="blocked",
                risk_level="forbidden",
                reason=f"Tool '{tool_name}' is not enabled in mode '{active_profile.capability_mode.value}'.",
            )
            return {
                "tool_result": (
                    f"Error: tool '{tool_name}' is not available in mode "
                    f"'{active_profile.capability_mode.value}'. Available tools: {', '.join(allowed_names) or 'none'}."
                ),
                "pending_approval": None,
                "next_action": "tool_call",
                "tool_call_count": state.get("tool_call_count", 0) + 1,
            }

        if not tool_input:
            return {
                "tool_result": "Error: 'input' field is empty.",
                "pending_approval": None,
                "next_action": "tool_call",
            }

        requires_approval, risk_level, reason = spec.check_approval(tool_input)
        if risk_level == "forbidden":
            audit_execution(
                profile_name=active_profile.name,
                capability_mode=active_profile.capability_mode.value,
                tool_name=tool_name,
                tool_input=tool_input,
                decision="blocked",
                risk_level="forbidden",
                reason=reason,
            )
            return {
                "tool_result": f"Error: {reason}",
                "pending_approval": None,
                "next_action": "tool_call",
                "tool_call_count": state.get("tool_call_count", 0) + 1,
            }

        if requires_approval:
            approval_payload = {
                "approval_id": uuid.uuid4().hex,
                "tool": tool_name,
                "input": tool_input,
                "risk_level": risk_level,
                "reason": reason,
            }
            audit_execution(
                profile_name=active_profile.name,
                capability_mode=active_profile.capability_mode.value,
                tool_name=tool_name,
                tool_input=tool_input,
                decision="pending_approval",
                risk_level=risk_level,
                reason=reason,
            )
            return {
                "pending_approval": approval_payload,
                "next_action": "needs_approval",
            }

        # Safe / auto-approved execution
        started = time.perf_counter()
        result = spec.handler(tool_input)
        duration_ms = int((time.perf_counter() - started) * 1000)

        audit_execution(
            profile_name=active_profile.name,
            capability_mode=active_profile.capability_mode.value,
            tool_name=tool_name,
            tool_input=tool_input,
            decision="auto_approved",
            risk_level=risk_level,
            reason=reason,
        )

        trace = list(state.get("tool_trace") or [])
        trace.append({
            "tool": tool_name,
            "input": tool_input,
            "output": result,
            "approved": True,
            "duration_ms": duration_ms,
        })

        return {
            "tool_result": result,
            "pending_approval": None,
            "next_action": "tool_call",
            "tool_call_count": state.get("tool_call_count", 0) + 1,
            "tool_trace": trace,
        }

    def respond_node(state: AgentState) -> dict:
        reply = state.get("llm_output") or ""
        new_message = {"role": "assistant", "content": reply}
        sys_prompt = state.get("system_prompt") or build_system_prompt(active_profile, active_registry)
        trace = list(state.get("tool_trace") or [])

        turn_id = log_interaction(
            user_input=state["user_input"],
            aj_response=reply,
            system_prompt=sys_prompt,
            domain=active_profile.dataset_domain,
            outcome="accepted",
            tool_trace=trace if trace else None,
            turn_id=state.get("turn_id"),
        )

        _, rolling_summary = compress_history(
            list(state["messages"]) + [{"role": "user", "content": state["user_input"]}, new_message],
            existing_summary=state.get("rolling_summary"),
        )

        return {
            "messages": [new_message],
            "rolling_summary": rolling_summary,
            "screen_capture": None,
            "images": [],
            "memory_context": None,
            "tool_result": None,
            "pending_approval": None,
            "tool_call_count": 0,
            "turn_id": turn_id,
        }

    def router(state: AgentState) -> str:
        return state["next_action"]

    def tool_router(state: AgentState) -> str:
        if state.get("next_action") == "needs_approval":
            return "needs_approval"
        return "tool_call"

    graph = StateGraph(AgentState)
    graph.add_node("vision_node", vision_node)
    graph.add_node("memory_node", memory_node)
    graph.add_node("llm_node", llm_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("respond_node", respond_node)

    graph.add_conditional_edges(
        START,
        entry_router,
        {"vision_node": "vision_node", "llm_node": "llm_node"},
    )
    graph.add_edge("vision_node", "memory_node")
    graph.add_edge("memory_node", "llm_node")

    graph.add_conditional_edges(
        "llm_node",
        router,
        {"tool_call": "tool_node", "respond": "respond_node"},
    )

    graph.add_conditional_edges(
        "tool_node",
        tool_router,
        {"tool_call": "llm_node", "needs_approval": END},
    )

    graph.add_edge("respond_node", END)
    return graph.compile()


def run_interactive():
    """Standalone CLI adapter built on top of AJRuntime."""
    from core.runtime import AJRuntime

    logging.basicConfig(level=logging.WARNING)
    runtime = AJRuntime(profile_name="general")

    print("=== Augmented Jackdaw (AJ) - Local AI Agent ===")
    print("Type 'exit' to quit.\n")

    session_id = "cli-default"
    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if user_input.lower() in ("exit", "quit", "q"):
                print("Goodbye.")
                break
            if not user_input:
                continue

            result = runtime.run_turn(user_input, session_id=session_id)

            while result.status == "needs_approval" and result.pending_approval:
                req = result.pending_approval
                print("\n" + "=" * 60)
                print(f"[AJ] Wants to run tool '{req.tool}' (risk={req.risk_level}):")
                print(f"  Reason: {req.reason}")
                print(f"  >>> {req.command}")
                print("=" * 60)
                choice = input("Approve? [Y/n]: ").strip().lower()
                approved = choice in ("", "y", "yes")
                result = runtime.resume_approval(
                    session_id=session_id,
                    approval_id=req.approval_id,
                    approved=approved,
                )

            if result.response:
                print(f"\nAJ: {result.response}\n")
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        logging.basicConfig(level=logging.INFO)
        app = build_graph()
        out = app.invoke({
            "messages": [],
            "rolling_summary": None,
            "user_input": "Hello",
            "llm_output": None,
            "tool_result": None,
            "screen_capture": None,
            "images": [],
            "capture_screen": False,
            "memory_context": None,
            "next_action": "",
            "pending_approval": None,
            "tool_call_count": 0,
            "tool_trace": [],
            "profile_name": "general",
            "system_prompt": None,
            "force_json_retry": False,
            "turn_id": None,
            "resume_from_tool": False,
        })
        print("Result:", out["messages"])
    else:
        run_interactive()
