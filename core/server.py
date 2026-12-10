"""
Local FastAPI Service Daemon for Augmented Jackdaw (`AJ Core`).

Allows external host applications (such as Data Organizer's Tauri/Rust/Python UI)
to interact with AJ over localhost HTTP+JSON with full non-blocking approval
handling, scoped profiles, VRAM status/eviction, and training feedback.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from core.runtime import AJRuntime, TurnResult


class ChatRequest(BaseModel):
    user_input: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    profile_name: Optional[str] = None
    images: List[str] = Field(default_factory=list)
    capture_screen: Optional[bool] = None


class ApprovalDecisionRequest(BaseModel):
    session_id: str
    approved: bool


class FeedbackRequest(BaseModel):
    turn_id: str
    outcome: str  # "accepted" | "rejected" | "corrected"
    profile_name: Optional[str] = None
    corrected_response: Optional[str] = None


def _serialize_turn(res: TurnResult) -> dict:
    payload = {
        "status": res.status,
        "session_id": res.session_id,
        "turn_id": res.turn_id,
        "response": res.response,
        "tool_trace": res.tool_trace,
        "pending_approval": None,
    }
    if res.pending_approval is not None:
        payload["pending_approval"] = {
            "approval_id": res.pending_approval.approval_id,
            "tool": res.pending_approval.tool,
            "command": res.pending_approval.command,
            "risk_level": res.pending_approval.risk_level,
            "reason": res.pending_approval.reason,
        }
    return payload


def create_app(runtime: Optional[AJRuntime] = None) -> FastAPI:
    rt = runtime or AJRuntime(profile_name="general")
    app = FastAPI(title="Augmented Jackdaw (AJ Core)", version="2.0.0")
    app.state.runtime = rt

    @app.get("/health")
    def health():
        vram = rt.arbiter.status()
        return {
            "status": "ok",
            "default_profile": rt.default_profile_name,
            "profiles": list(rt.profiles.keys()),
            "vram_state": vram.state,
            "model_loaded": rt.engine.model is not None,
            "has_vision": rt.engine.has_vision,
        }

    @app.get("/v1/profiles")
    def list_profiles():
        return {
            name: {
                "capability_mode": p.capability_mode.value,
                "memory_namespace": p.memory_namespace,
                "dataset_domain": p.dataset_domain,
                "allow_web_search": p.allow_web_search,
            }
            for name, p in rt.profiles.items()
        }

    @app.post("/v1/chat")
    def chat(req: ChatRequest):
        if req.profile_name and req.profile_name not in rt.profiles:
            raise HTTPException(status_code=404, detail=f"Unknown profile '{req.profile_name}'")
        res = rt.run_turn(
            req.user_input,
            session_id=req.session_id,
            profile_name=req.profile_name,
            images=req.images,
            capture_screen=req.capture_screen,
        )
        return _serialize_turn(res)

    @app.post("/v1/approvals/{approval_id}")
    def resolve_approval(approval_id: str, req: ApprovalDecisionRequest):
        res = rt.resume_approval(
            session_id=req.session_id,
            approval_id=approval_id,
            approved=req.approved,
        )
        if res.status == "error":
            raise HTTPException(status_code=400, detail=res.response or "Invalid approval resolution")
        return _serialize_turn(res)

    @app.post("/v1/feedback")
    def record_feedback(req: FeedbackRequest):
        try:
            ok = rt.record_feedback(
                turn_id=req.turn_id,
                outcome=req.outcome,
                profile_name=req.profile_name,
                corrected_response=req.corrected_response,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"updated": ok, "turn_id": req.turn_id, "outcome": req.outcome}

    @app.get("/v1/vram/status")
    def vram_status():
        s = rt.arbiter.status()
        return {
            "state": s.state,
            "holder_pid": s.holder_pid,
            "domain": s.domain,
            "last_inference_at": s.last_inference_at,
            "loaded_adapter": rt.engine.loaded_adapter_path,
            "has_vision": rt.engine.has_vision,
        }

    @app.post("/v1/vram/evict")
    def vram_evict():
        rt.arbiter.evict_inference(reason="http_request")
        return {"evicted": True, "state": rt.arbiter.status().state}

    return app
