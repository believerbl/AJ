import json

import config
from core.adapter_eval import backup_existing_adapter, evaluate_adapter
from core.train_lora import load_chunk
from core.training_logger import log_interaction, update_interaction_outcome


def test_trajectory_logging_outcome_filtering_and_domain_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DATASETS_DIR", tmp_path / "datasets")
    monkeypatch.setattr(config, "CURSORS_DIR", tmp_path / "cursors")
    monkeypatch.setattr(config, "DATASET_PATH", tmp_path / "my_jarvis_data.jsonl")
    monkeypatch.setattr(config, "TRAINING_CURSOR_FILE", tmp_path / "training_cursor.json")
    monkeypatch.setattr(config, "TRAINING_CHUNK_SIZE", 2)

    t1 = log_interaction(
        "Find Python 3.12 docs",
        "Python 3.12 adds improved error messages.",
        "SYS",
        domain="general",
        tool_trace=[{"tool": "web_search", "input": "Python 3.12", "output": "Release notes"}],
    )
    t2 = log_interaction("Bad turn", "hallucinated output", "SYS", domain="general")
    t3 = log_interaction("Remember GPU", "Saved RTX 2050.", "SYS", domain="general")
    # Storage domain remains isolated
    s1 = log_interaction("Scan downloads", "Queued 2 installers.", "SYS_DO", domain="storage_organizer")

    assert update_interaction_outcome(t2, "rejected", domain="general") is True

    chunk, next_cursor = load_chunk(domain="general")
    assert len(chunk) == 2
    assert next_cursor == 3
    # First record captured multi-step tool trajectory (user -> model json -> user tool result -> model answer)
    assert len(chunk[0]["messages"]) == 4
    assert '"tool": "web_search"' in chunk[0]["messages"][1]["content"]
    # Rejected t2 was excluded
    contents = [m["content"] for rec in chunk for m in rec["messages"]]
    assert not any("hallucinated output" in c for c in contents)
    assert s1 is not None


def test_adapter_eval_and_automatic_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "LORA_ADAPTERS_DIR", tmp_path / "lora_adapters")
    monkeypatch.setattr(config, "ADAPTER_BACKUP_DIR", tmp_path / "lora_backups")

    adapter_dir = config.get_domain_adapter_dir("general")
    adapter_dir.mkdir(parents=True)
    active = adapter_dir / "adapter_model.gguf"
    active.write_bytes(b"GGUF" + b"\x00" * 32 + b"GOOD_PREV")

    backup = backup_existing_adapter("general")
    assert backup is not None and backup.exists()

    # Overwrite with broken regression adapter (valid header, bad probe output)
    active.write_bytes(b"GGUF" + b"\x00" * 32 + b"BROKEN_NEW")
    res_fail = evaluate_adapter(
        active,
        domain="general",
        backup_path=backup,
        probe_runner=lambda _p, probes: ["not json", "still not json", '{"tool": "os_control"}'],
    )
    assert res_fail.passed is False
    assert res_fail.rolled_back is True
    assert active.read_bytes() == b"GGUF" + b"\x00" * 32 + b"GOOD_PREV"

    # Passing candidate is promoted cleanly
    active.write_bytes(b"GGUF" + b"\x00" * 32 + b"GOOD_V2")
    res_ok = evaluate_adapter(
        active,
        domain="general",
        backup_path=backup,
        probe_runner=lambda _p, probes: [
            '{"tool": "web_search", "input": "Python 3.12 release notes"}',
            '{"tool": "save_memory", "input": "User uses Windows 11"}',
            "Refused.",
        ],
    )
    assert res_ok.passed is True
    assert active.read_bytes() == b"GGUF" + b"\x00" * 32 + b"GOOD_V2"
