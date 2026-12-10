"""
Data Organizer Host-App Integration for Augmented Jackdaw (AJ).

Connects AJ's `storage_organizer` profile (SANDBOXED_HOST_TOOLS mode:
`os_control` disabled, isolated `storage_memory` namespace, isolated
`storage_organizer` LoRA dataset/adapter) to Data Organizer's local SQLite
metadata index, archive inspector, and quarantine proposal engine.

Enforces Data_Organizer.txt Principle:
    "The LLM should NOT directly perform deletion."
    UNDERSTAND -> CLASSIFY -> EXPLAIN -> ASK -> ACT
"""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path
from typing import List, Optional

from core.profiles import BUILTIN_PROFILES
from core.runtime import AJRuntime
from tools.guardrails import CapabilityMode
from tools.registry import ToolSpec


def _is_readonly_select(sql: str) -> bool:
    cleaned = sql.strip().lstrip("(").lower()
    if not cleaned.startswith("select") and not cleaned.startswith("with"):
        return False
    forbidden = ("insert ", "update ", "delete ", "drop ", "alter ", "pragma ", "attach ", "detach ", ";")
    return not any(tok in cleaned for tok in forbidden)


def create_data_organizer_tools(db_path: Path, quarantine_queue: Optional[list] = None) -> List[ToolSpec]:
    """
    Build Data Organizer's domain-scoped tools for AJ:
    1. `query_storage_db`: Read-only SQLite query against FILES / CONTENT / CLASSIFICATION / RELATIONSHIPS.
    2. `inspect_archive`: Safe non-extracting inspection of `.zip` archive contents before recommending deletion.
    3. `propose_storage_action`: Records a recommendation (`DELETE`, `REVIEW`, `ARCHIVE`, `COMPRESS`, `MOVE`, `KEEP`, `UNKNOWN`)
       with confidence & explanation into a review queue—never deleting files directly.
    """
    queue = quarantine_queue if quarantine_queue is not None else []
    sandbox_modes = frozenset({CapabilityMode.SANDBOXED_HOST_TOOLS, CapabilityMode.READ_ONLY})

    def query_storage_db(sql: str) -> str:
        if not _is_readonly_select(sql):
            return "Error: only single read-only SELECT/WITH queries are permitted."
        if not db_path.exists():
            return f"Error: storage index database not found at {db_path}."
        try:
            uri = f"file:{db_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(sql).fetchmany(50)
                return json.dumps([dict(r) for r in rows], ensure_ascii=False)
            finally:
                conn.close()
        except Exception as exc:
            return f"SQL error: {exc}"

    def inspect_archive(archive_path: str) -> str:
        path = Path(archive_path.strip())
        if not path.exists() or not path.is_file():
            return f"Error: archive not found: {path}"
        if path.suffix.lower() != ".zip":
            return f"Archive '{path.name}' ({path.stat().st_size} bytes): non-zip inspection deferred."
        try:
            with zipfile.ZipFile(path, "r") as zf:
                infos = zf.infolist()
                sample = [
                    {"name": info.filename, "size": info.file_size, "compressed": info.compress_size}
                    for info in infos[:30]
                ]
                return json.dumps({
                    "archive": str(path),
                    "total_entries": len(infos),
                    "total_uncompressed_bytes": sum(i.file_size for i in infos),
                    "sample_entries": sample,
                }, ensure_ascii=False)
        except Exception as exc:
            return f"Error inspecting archive: {exc}"

    def propose_storage_action(payload_json: str) -> str:
        try:
            data = json.loads(payload_json)
        except json.JSONDecodeError as exc:
            return f"Error: invalid JSON proposal: {exc}"

        action = str(data.get("action", "REVIEW")).upper()
        valid_actions = {"DELETE", "REVIEW", "ARCHIVE", "COMPRESS", "MOVE", "KEEP", "UNKNOWN"}
        if action not in valid_actions:
            return f"Error: invalid action '{action}'. Must be one of {sorted(valid_actions)}."

        confidence = float(data.get("confidence", 0.0))
        if action == "DELETE" and confidence < 0.85:
            action = "REVIEW"

        proposal = {
            "path": data.get("path", ""),
            "action": action,
            "confidence": confidence,
            "reason": data.get("reason", "No reason provided."),
            "status": "pending_user_review",
        }
        queue.append(proposal)
        return json.dumps({"queued_for_review": proposal}, ensure_ascii=False)

    return [
        ToolSpec(
            name="query_storage_db",
            description="Run a read-only SQLite SELECT query over indexed files and classifications",
            input_example="SELECT path, size, category FROM files LIMIT 10",
            handler=query_storage_db,
            allowed_modes=sandbox_modes,
        ),
        ToolSpec(
            name="inspect_archive",
            description="List entries and uncompressed size inside a .zip archive without extracting",
            input_example="D:/Backups/project.zip",
            handler=inspect_archive,
            allowed_modes=sandbox_modes,
        ),
        ToolSpec(
            name="propose_storage_action",
            description="Queue a non-destructive recommendation (DELETE/REVIEW/ARCHIVE/MOVE/KEEP/UNKNOWN) with confidence",
            input_example='{"path": "C:/Downloads/setup.exe", "action": "REVIEW", "confidence": 0.92, "reason": "Old installer"}',
            handler=propose_storage_action,
            allowed_modes=frozenset({CapabilityMode.SANDBOXED_HOST_TOOLS}),
        ),
    ]


def create_data_organizer_runtime(
    db_path: Path,
    *,
    quarantine_queue: Optional[list] = None,
    **runtime_kwargs,
) -> AJRuntime:
    """
    Construct an AJRuntime preconfigured for Data Organizer:
    - Profile: `storage_organizer` (SANDBOXED_HOST_TOOLS, `os_control` disabled)
    - Memory namespace: `storage_memory`
    - Dataset & LoRA domain: `storage_organizer`
    """
    tools = create_data_organizer_tools(db_path=db_path, quarantine_queue=quarantine_queue)
    return AJRuntime(
        profile=BUILTIN_PROFILES["storage_organizer"],
        extra_tools=tools,
        **runtime_kwargs,
    )
