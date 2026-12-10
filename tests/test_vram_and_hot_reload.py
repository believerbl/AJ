import time

import config
from core.llm_engine import LLMEngine
from core.vram_arbiter import VRAMArbiter


def test_vram_arbiter_evicts_inference_before_training_and_preempts(tmp_path):
    arbiter = VRAMArbiter(lease_file=tmp_path / "vram_lease.json")
    events = []

    arbiter.register_inference_evictor(lambda: events.append("evict_inference"))
    arbiter.register_training_preemptor(lambda: events.append("preempt_training"))

    assert arbiter.acquire_inference("general") is True
    assert arbiter.status().state == "inference"

    # Acquiring training must evict resident inference first
    assert arbiter.acquire_training("general") is True
    assert "evict_inference" in events
    assert arbiter.status().state == "training"

    # Incoming inference preempts active training
    assert arbiter.acquire_inference("storage_organizer") is True
    assert "preempt_training" in events
    assert arbiter.status().state == "inference"

    # Idle eviction releases VRAM
    assert arbiter.evict_if_idle(idle_seconds=0) is True
    assert arbiter.status().state == "idle"


def test_llm_engine_detects_domain_and_mtime_hot_reload(tmp_path, monkeypatch):
    gen_dir = tmp_path / "lora_adapter"
    sto_dir = tmp_path / "lora_adapters" / "storage_organizer"
    gen_dir.mkdir(parents=True)
    sto_dir.mkdir(parents=True)

    gen_gguf = gen_dir / "adapter_model.gguf"
    sto_gguf = sto_dir / "adapter_model.gguf"
    gen_gguf.write_bytes(b"GGUF_V1")
    sto_gguf.write_bytes(b"GGUF_STO")

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "LORA_ADAPTERS_DIR", tmp_path / "lora_adapters")

    engine = LLMEngine()
    engine.model = object()
    engine.loaded_domain = "general"
    engine.loaded_adapter_path = str(gen_gguf)
    engine.loaded_adapter_mtime = gen_gguf.stat().st_mtime

    # Same domain, unchanged mtime -> no reload needed
    assert engine.adapter_needs_reload("general") is False

    # Updated mtime on disk -> hot reload triggered
    time.sleep(0.02)
    gen_gguf.write_bytes(b"GGUF_V2")
    assert engine.adapter_needs_reload("general") is True

    # Switching to storage_organizer domain -> reload triggered
    engine.loaded_adapter_mtime = gen_gguf.stat().st_mtime
    assert engine.adapter_needs_reload("storage_organizer") is True
