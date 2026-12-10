from PIL import Image

from core.context_manager import compress_history
from core.llm_engine import JSON_OBJECT_GBNF, LLMEngine
from core.orchestrator import extract_json
from sensory.vision import VisionPipeline, should_capture_screen


def test_demand_driven_vision_and_image_file_encoding(tmp_path):
    assert should_capture_screen("Hello, how are you?") is False
    assert should_capture_screen("Summarize my Downloads folder") is False
    assert should_capture_screen("What error is on my screen right now?") is True
    assert should_capture_screen("Analyze this", explicit_capture=True) is True

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (400, 300), color=(20, 120, 200)).save(img_path)

    pipeline = VisionPipeline()
    uri = pipeline.encode_image_file(str(img_path))
    assert uri.startswith("data:image/jpeg;base64,")


def test_sliding_window_context_compression_and_prompt_injection():
    history = []
    for i in range(10):
        history.append({"role": "user", "content": f"Question {i}"})
        history.append({"role": "assistant", "content": f"Answer {i}"})

    recent, summary = compress_history(history, max_recent_turns=3, token_budget=5000)
    assert len(recent) == 6
    assert recent[0]["content"] == "Question 7"
    assert summary is not None and "Question 0" in summary

    engine = LLMEngine()
    prompt = engine.build_prompt("Latest question", history, image_count=1)
    assert "[Conversation Summary]" in prompt
    assert "[Visual Input Note: 1 image(s) provided" in prompt


def test_extract_json_handles_fences_and_nested_strings():
    raw = '```json\n{"tool": "os_control", "input": "echo {hello}"}\n```\nSure, running that now.'
    extracted = extract_json(raw)
    assert extracted == '{"tool": "os_control", "input": "echo {hello}"}'


def test_gbnf_grammar_compiles_and_presets_apply():
    from core import llm_engine as llm_mod

    if llm_mod.LlamaGrammar is not None:
        grammar = llm_mod.LlamaGrammar.from_string(JSON_OBJECT_GBNF)
        assert grammar is not None

    captured_calls = []

    class DummyLlama:
        def __call__(self, prompt, **kwargs):
            captured_calls.append(kwargs)
            return {"choices": [{"text": '{"ok": true}'}]}

    engine = LLMEngine()
    engine.model = DummyLlama()
    out = engine.generate("Classify", preset="classification", force_json=True)
    assert out == '{"ok": true}'
    assert captured_calls[0]["temperature"] == 0.1
    if llm_mod.LlamaGrammar is not None:
        assert "grammar" in captured_calls[0]

