"""
Context Window Compression for Augmented Jackdaw (AJ).

Keeps multi-turn conversations and evidence-heavy host queries inside
the 8192-token context ceiling via sliding-window retention + rolling
deterministic summarization of evicted turns.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import config


def estimate_tokens(text: str) -> int:
    """Fast character-based token estimate (~4 chars/token for English/JSON)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def compress_history(
    messages: List[dict],
    existing_summary: Optional[str] = None,
    max_recent_turns: int = config.SLIDING_WINDOW_TURNS,
    token_budget: int = config.SUMMARY_TRIGGER_TOKENS,
) -> Tuple[List[dict], Optional[str]]:
    """
    Keep the most recent `max_recent_turns` user/assistant pairs verbatim while
    rolling older turns into a compact `rolling_summary` string whenever
    history exceeds the turn window or token budget.
    """
    if not messages:
        return [], existing_summary

    max_messages = max(2, max_recent_turns * 2)
    total_tokens = sum(estimate_tokens(m.get("content", "")) for m in messages)

    if len(messages) <= max_messages and total_tokens <= token_budget:
        return list(messages), existing_summary

    # Split into evicted older messages and retained recent window
    split_idx = max(0, len(messages) - max_messages)
    # Trim further if the recent slice itself still blows past token_budget
    recent = list(messages[split_idx:])
    evicted = list(messages[:split_idx])

    while len(recent) > 2 and sum(estimate_tokens(m.get("content", "")) for m in recent) > token_budget:
        evicted.append(recent.pop(0))

    summary_lines: List[str] = []
    if existing_summary:
        summary_lines.append(existing_summary.strip())

    for msg in evicted:
        role = "User" if msg.get("role") == "user" else "AJ"
        content = " ".join(str(msg.get("content", "")).split())
        if len(content) > 180:
            content = content[:177] + "..."
        if content:
            summary_lines.append(f"- {role}: {content}")

    merged_summary = "\n".join(summary_lines[-16:]) if summary_lines else None
    return recent, merged_summary
