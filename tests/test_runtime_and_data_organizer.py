import json
import sqlite3
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

import config
from core.runtime import AJRuntime
from core.server import create_app
from core.vram_arbiter import VRAMArbiter
from integrations.data_organizer import create_data_organizer_runtime


class FakeLLMEngine:
    """Deterministic fake engine matching LLMEngine's interface for fast tests."""

    def __init__(self, scripted_outputs):
        self._outputs = list(scripted_outputs)
        self.model = object()
        self.loaded_domain = "general"
        self.loaded_adapter_path = None
        self.has_vision = False
        self.prompts_seen = []

    def ensure_loaded(self, domain: str = "general") -> bool:
        self.loaded_domain = domain
        if self.model is None:
            self.model = object()
        return True

    def build_prompt(self, user_input: str, messages, **kwargs) -> str:
        self.prompts_seen.append({"user_input": user_input, **kwargs})
        return f"PROMPT:{user_input}"

    def generate(self, prompt: str, **kwargs) -> str:
        if not self._outputs:
            return "Done."
        return self._outputs.pop(0)

    def close(self):
        self.model = None


class FakeMemoryStore:
    def __init__(self, namespace: str):
        self.namespace = namespace
        self.items = []

    def add_memory(self, text: str) -> str:
        self.items.append(text)
        return f"Memory saved ({self.namespace}): {text}"

    def query_memory(self, query: str, k: int = 3):
        if not self.items:
            return None
        return "\n".join(self.items[-k:])


class FakeMemoryManager:
    def __init__(self):
        self.stores = {}

    def get(self, namespace: str = "aj_memory"):
        if namespace not in self.stores:
            self.stores[namespace] = FakeMemoryStore(namespace)
        return self.stores[namespace]


def test_non_blocking_approval_interrupt_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", tmp_path / "audit.jsonl")
    monkeypatch.setattr(config, "DATASET_PATH", tmp_path / "general.jsonl")

    engine = FakeLLMEngine([
        '{"tool": "os_control", "input": "mkdir test_dir"}',
        "Created test_dir after approval.",
    ])
    mem = FakeMemoryManager()
    arbiter = VRAMArbiter(lease_file=tmp_path / "lease.json")
    runtime = AJRuntime(profile_name="general", engine=engine, memory_manager=mem, arbiter=arbiter)

    res1 = runtime.run_turn("Create a directory", session_id="s1")
    assert res1.status == "needs_approval"
    assert res1.pending_approval is not None
    assert res1.pending_approval.tool == "os_control"
    assert res1.pending_approval.command == "mkdir test_dir"

    # Deny execution safely without blocking stdin
    res2 = runtime.resume_approval(
        session_id="s1",
        approval_id=res1.pending_approval.approval_id,
        approved=False,
    )
    assert res2.status == "completed"
    assert res2.tool_trace[0]["approved"] is False
    assert "User denied execution" in res2.tool_trace[0]["output"]


def test_data_organizer_sandboxed_tools_and_blocks_os_control(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", tmp_path / "audit.jsonl")
    monkeypatch.setattr(config, "DATASETS_DIR", tmp_path / "datasets")

    # Build a small SQLite index DB + sample zip archive
    db_path = tmp_path / "storage.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE files (path TEXT, size INTEGER, category TEXT)")
    conn.execute("INSERT INTO files VALUES ('C:/Downloads/installer.exe', 102400, 'installer')")
    conn.commit()
    conn.close()

    zip_path = tmp_path / "project.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("src/main.py", "print('hello')")

    quarantine_queue = []
    engine = FakeLLMEngine([
        '{"tool": "os_control", "input": "del C:/Downloads/installer.exe"}',
        "Cannot run OS commands in Data Organizer mode.",
        '{"tool": "query_storage_db", "input": "SELECT path, size, category FROM files"}',
        f'{{"tool": "inspect_archive", "input": "{zip_path.as_posix()}"}}',
        '{"tool": "propose_storage_action", "input": {"path": "C:/Downloads/installer.exe", "action": "DELETE", "confidence": 0.60, "reason": "Old installer"}}',
        "I reviewed your index and queued installer.exe for manual REVIEW (confidence 0.60).",
    ])
    mem = FakeMemoryManager()
    arbiter = VRAMArbiter(lease_file=tmp_path / "lease.json")
    runtime = create_data_organizer_runtime(
        db_path=db_path,
        quarantine_queue=quarantine_queue,
        engine=engine,
        memory_manager=mem,
        arbiter=arbiter,
    )

    res_blocked = runtime.run_turn("Delete installer directly", session_id="do-1")
    assert res_blocked.status == "completed"
    assert res_blocked.tool_trace == []

    res = runtime.run_turn("Check Downloads for cleanup", session_id="do-1")
    assert res.status == "completed"
    assert [t["tool"] for t in res.tool_trace] == [
        "query_storage_db",
        "inspect_archive",
        "propose_storage_action",
    ]
    assert "installer.exe" in res.tool_trace[0]["output"]
    assert "src/main.py" in res.tool_trace[1]["output"]
    # Confidence 0.60 DELETE was automatically downgraded to REVIEW
    assert len(quarantine_queue) == 1
    assert quarantine_queue[0]["action"] == "REVIEW"


def test_fastapi_server_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", tmp_path / "audit.jsonl")
    monkeypatch.setattr(config, "DATASET_PATH", tmp_path / "general.jsonl")

    engine = FakeLLMEngine([
        '{"tool": "os_control", "input": "mkdir server_test"}',
        "Approved and completed.",
    ])
    mem = FakeMemoryManager()
    arbiter = VRAMArbiter(lease_file=tmp_path / "lease.json")
    rt = AJRuntime(profile_name="general", engine=engine, memory_manager=mem, arbiter=arbiter)
    client = TestClient(create_app(runtime=rt))

    assert client.get("/health").status_code == 200
    assert "storage_organizer" in client.get("/v1/profiles").json()

    chat_res = client.post("/v1/chat", json={"user_input": "Make dir", "session_id": "http-1"}).json()
    assert chat_res["status"] == "needs_approval"
    approval_id = chat_res["pending_approval"]["approval_id"]

    resumed = client.post(
        f"/v1/approvals/{approval_id}",
        json={"session_id": "http-1", "approved": False},
    ).json()
    assert resumed["status"] == "completed"

    fb = client.post(
        "/v1/feedback",
        json={"turn_id": resumed["turn_id"], "outcome": "rejected"},
    ).json()
    assert fb["updated"] is True

    evict = client.post("/v1/vram/evict").json()
    assert evict["evicted"] is True
    assert client.get("/v1/vram/status").json()["state"] == "idle"
