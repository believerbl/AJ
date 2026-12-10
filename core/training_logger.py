"""
Training Logger — Trajectory Capture & Outcome Filtering.

Logs complete, outcome-tagged interactions in Gemma chat format (.jsonl),
isolated by domain (e.g. "general" vs "storage_organizer").

Captures:
- Full multi-step tool trajectories (`user -> tool_call -> tool_result -> final_answer`)
  when tools were executed cleanly.
- Outcome status (`accepted` | `corrected` | `rejected` | `pending`) so
  `train_lora.py` only trains on high-quality, non-rejected turns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import config

logger = logging.getLogger(__name__)

# Backward-compatible constant pointing at general dataset
DATASET_PATH = config.DATASET_PATH


def _gemma_format_messages(messages: List[dict]) -> dict:
    return {"messages": messages}


def _gemma_format(system_prompt: str, user_input: str, aj_response: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"{system_prompt}\n\n{user_input}"},
            {"role": "model", "content": aj_response},
        ]
    }


def _build_trajectory_messages(
    *,
    system_prompt: str,
    user_input: str,
    aj_response: str,
    tool_trace: Optional[List[dict]] = None,
) -> List[dict]:
    """
    Build multi-turn Gemma messages capturing tool calls, observations,
    and final synthesis when tools were used.
    """
    if not tool_trace:
        return [
            {"role": "user", "content": f"{system_prompt}\n\n{user_input}"},
            {"role": "model", "content": aj_response},
        ]

    msgs: List[dict] = [
        {"role": "user", "content": f"{system_prompt}\n\n{user_input}"},
    ]

    for idx, step in enumerate(tool_trace, 1):
        tool_name = step.get("tool", "")
        tool_input = step.get("input", "")
        tool_output = str(step.get("output", ""))
        clean_call = json.dumps({"tool": tool_name, "input": tool_input}, ensure_ascii=False)
        msgs.append({"role": "model", "content": clean_call})
        msgs.append({
            "role": "user",
            "content": (
                f"[Tool result - step {idx}]\n{tool_output}\n[/Tool result]\n\n"
                "Now use the tool result above to answer the user request in plain text."
            ),
        })

    msgs.append({"role": "model", "content": aj_response})
    return msgs


def log_interaction(
    user_input: str,
    aj_response: str,
    system_prompt: str,
    tool_name: Optional[str] = None,
    tool_input: Optional[str] = None,
    *,
    domain: str = "general",
    outcome: str = "accepted",
    tool_trace: Optional[List[dict]] = None,
    turn_id: Optional[str] = None,
) -> Optional[str]:
    """
    Log a complete interaction trajectory to the domain's JSONL dataset.
    Returns the unique turn_id if written, else None.
    """
    if not user_input.strip() or not aj_response.strip():
        return None

    resolved_turn_id = turn_id or uuid.uuid4().hex
    messages = _build_trajectory_messages(
        system_prompt=system_prompt,
        user_input=user_input,
        aj_response=aj_response,
        tool_trace=tool_trace,
    )

    record = _gemma_format_messages(messages)
    record["_meta"] = {
        "turn_id": resolved_turn_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "domain": domain,
        "outcome": outcome,
        "tool": tool_name or (tool_trace[0].get("tool") if tool_trace else None),
        "tool_input": tool_input or (tool_trace[0].get("input") if tool_trace else None),
        "tool_steps": len(tool_trace) if tool_trace else 0,
        "id": hashlib.md5(f"{domain}:{user_input}:{aj_response}".encode("utf-8")).hexdigest(),
    }

    target_path = config.get_domain_dataset_path(domain)
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.debug(f"[training_logger] logged turn {resolved_turn_id} (domain={domain}, outcome={outcome})")
        return resolved_turn_id
    except Exception as e:
        logger.error(f"[training_logger] failed to write {target_path}: {e}")
        return None


def update_interaction_outcome(
    turn_id: str,
    outcome: str,
    *,
    domain: str = "general",
    corrected_response: Optional[str] = None,
) -> bool:
    """
    Update the outcome tag (`accepted` | `rejected` | `corrected`) of a logged turn
    in-place so rejected or hallucinated responses are excluded from future QLoRA chunks.
    """
    if outcome not in ("accepted", "rejected", "corrected", "pending"):
        raise ValueError(f"Unsupported outcome: {outcome}")

    target_path = config.get_domain_dataset_path(domain)
    if not target_path.exists():
        return False

    updated = False
    new_lines: List[str] = []
    try:
        with open(target_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    new_lines.append(line)
                    continue

                meta = rec.get("_meta", {})
                if meta.get("turn_id") == turn_id or meta.get("id") == turn_id:
                    meta["outcome"] = outcome
                    meta["updated_at"] = datetime.now(timezone.utc).isoformat()
                    rec["_meta"] = meta
                    if corrected_response and rec.get("messages"):
                        rec["messages"][-1]["content"] = corrected_response
                    updated = True
                new_lines.append(json.dumps(rec, ensure_ascii=False))

        if updated:
            with open(target_path, "w", encoding="utf-8") as f:
                for line in new_lines:
                    f.write(line + "\n")
        return updated
    except Exception as exc:
        logger.error(f"[training_logger] failed to update outcome: {exc}")
        return False


def is_record_trainable(record: dict) -> bool:
    """
    Determine whether a JSONL record is valid and eligible for QLoRA training.
    Filters out rejected turns, empty turns, and malformed message payloads.
    """
    meta = record.get("_meta") or {}
    if meta.get("outcome") == "rejected":
        return False

    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False

    for msg in messages:
        if not isinstance(msg, dict):
            return False
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("user", "model", "assistant", "system"):
            return False
        if not isinstance(content, str) or not content.strip():
            return False

    return True


def dataset_size(domain: str = "general") -> int:
    """Returns the number of logged interactions for a domain."""
    target_path = config.get_domain_dataset_path(domain)
    if not target_path.exists():
        return 0
    try:
        with open(target_path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except Exception:
        return 0
