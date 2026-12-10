import sys

import chromadb

import config
from memory.rag_memory import RAGMemory, ScopedMemoryManager
from tools.os_control import run_os_control


def test_scoped_memory_namespaces_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DB_DIR", str(tmp_path / "chroma"))
    # Reset shared ChromaDB client for isolated tmp_path testing
    import memory.rag_memory as rag_mod

    monkeypatch.setattr(rag_mod, "_SHARED_CLIENT", chromadb.PersistentClient(path=str(tmp_path / "chroma")))

    mgr = ScopedMemoryManager()
    aj_mem = mgr.get("aj_memory")
    storage_mem = mgr.get("storage_memory")

    aj_mem.add_memory("User prefers dark mode in VS Code.")
    storage_mem.add_memory("Downloads installer cleanup threshold is 90 days.")

    assert aj_mem.memory_count() == 1
    assert storage_mem.memory_count() == 1

    aj_res = aj_mem.query_memory("installer cleanup threshold")
    storage_res = storage_mem.query_memory("dark mode")

    assert "Downloads installer" not in (aj_res or "")
    assert "dark mode" not in (storage_res or "")


def test_os_control_blocks_forbidden_and_runs_python_with_active_interpreter():
    blocked = run_os_control("format D:")
    assert blocked.startswith("Error:")

    script = "import sys\nprint(sys.executable)\n"
    out = run_os_control(script)
    assert sys.executable.lower() in out.lower() or "python" in out.lower()
