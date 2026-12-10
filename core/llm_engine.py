import logging
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

# On Windows, expose bundled CUDA runtime DLLs from torch/lib and nvidia/*/bin to ctypes
if sys.platform == "win32":
    import site

    candidate_dll_dirs = []
    try:
        import torch

        candidate_dll_dirs.append(Path(torch.__file__).parent / "lib")
    except Exception:
        pass

    for sp_dir in site.getsitepackages() + [str(Path(sys.prefix) / "Lib" / "site-packages")]:
        nvidia_root = Path(sp_dir) / "nvidia"
        if nvidia_root.is_dir():
            for sub in nvidia_root.iterdir():
                for leaf in ("bin", "lib"):
                    candidate_dll_dirs.append(sub / leaf)

    for dll_dir in candidate_dll_dirs:
        if dll_dir.is_dir():
            try:
                os.add_dll_directory(str(dll_dir))
            except Exception:
                pass

_LLAMA_IMPORT_ERROR: Optional[str] = None
try:
    from llama_cpp import Llama, LlamaGrammar
except (ImportError, RuntimeError) as exc:
    Llama = None
    LlamaGrammar = None
    _LLAMA_IMPORT_ERROR = str(exc)

import config
from core.context_manager import compress_history

logger = logging.getLogger(__name__)

# Default standalone prompt (kept for backward compatibility)
SYSTEM_PROMPT = """\
You are Augmented Jackdaw (AJ), a local AI assistant built by Parimarjan. You run fully on-device.

To use a tool, output ONLY a single JSON object - nothing else before or after it:
{"tool": "web_search", "input": "your search query"}
{"tool": "os_control", "input": "shell command or python script"}
{"tool": "save_memory", "input": "a fact worth remembering long-term"}

Otherwise respond in plain text.\
"""

# Strict GBNF grammar enforcing a single valid JSON object (for structured/retry outputs)
JSON_OBJECT_GBNF = r"""
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
  )* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
ws     ::= ([ \t\n] ws)?
"""


def resolve_adapter_path(domain: str = "general") -> Optional[Path]:
    """
    Locate a GGUF LoRA adapter for the requested domain.
    For 'general', checks models/lora_adapter/; for other domains, checks
    models/lora_adapters/<domain>/.
    """
    adapter_dir = config.get_domain_adapter_dir(domain)
    if not adapter_dir.exists():
        return None

    for candidate in ("adapter_model.gguf", "lora_adapter.gguf", "adapter.gguf"):
        candidate_path = adapter_dir / candidate
        if candidate_path.exists():
            return candidate_path

    peft_names = [f.name for f in adapter_dir.glob("adapter_model.*")]
    if peft_names:
        logger.warning(
            f"Found PEFT adapter in {adapter_dir} ({peft_names}), "
            "but llama-cpp requires a .gguf adapter. Convert to GGUF to activate."
        )
    return None


def resolve_mmproj_path() -> Optional[Path]:
    """Locate an optional multimodal projector GGUF (mmproj) inside models/."""
    if config.MMPROJ_PATH and config.MMPROJ_PATH.exists():
        return config.MMPROJ_PATH
    for candidate in sorted(config.MODELS_DIR.glob("*mmproj*.gguf")):
        if candidate.is_file():
            return candidate
    return None


def _build_multimodal_chat_handler(mmproj_path: Path):
    """Best-effort selection of llama-cpp-python multimodal chat handler."""
    try:
        from llama_cpp import llama_chat_format
    except ImportError:
        return None

    name_lower = mmproj_path.name.lower()
    handler_cls = None
    if "gemma" in name_lower and hasattr(llama_chat_format, "Gemma3ChatHandler"):
        handler_cls = getattr(llama_chat_format, "Gemma3ChatHandler")
    elif "qwen" in name_lower and hasattr(llama_chat_format, "Qwen25VLChatHandler"):
        handler_cls = getattr(llama_chat_format, "Qwen25VLChatHandler")
    elif hasattr(llama_chat_format, "Llava15ChatHandler"):
        handler_cls = getattr(llama_chat_format, "Llava15ChatHandler")

    if handler_cls is None:
        return None

    try:
        return handler_cls(clip_model_path=str(mmproj_path), verbose=False)
    except Exception as exc:
        logger.warning(f"[LLMEngine] Failed to initialize multimodal handler {handler_cls}: {exc}")
        return None


class LLMEngine:
    """
    Local inference wrapper for quantized GGUF models via llama-cpp-python.

    Supports:
    - Domain-scoped LoRA adapters with live mtime hot-reloading
    - Optional multimodal mmproj GGUF vision handler
    - Task-based decoding presets & GBNF JSON grammar constraint
    - Clean VRAM eviction and lazy reload
    """

    def __init__(self):
        self.model: Optional[Any] = None
        self.loaded_domain: str = "general"
        self.loaded_adapter_path: Optional[str] = None
        self.loaded_adapter_mtime: float = 0.0
        self.loaded_mmproj_path: Optional[str] = None
        self.has_vision: bool = False
        self._json_grammar: Optional[Any] = None

    def _get_json_grammar(self) -> Optional[Any]:
        if LlamaGrammar is None:
            return None
        if self._json_grammar is None:
            try:
                self._json_grammar = LlamaGrammar.from_string(JSON_OBJECT_GBNF)
            except Exception as exc:
                logger.warning(f"[LLMEngine] Failed to compile JSON GBNF grammar: {exc}")
        return self._json_grammar

    def adapter_needs_reload(self, domain: str = "general") -> bool:
        """Check whether the requested domain or adapter mtime changed on disk."""
        if self.model is None:
            return True
        if domain != self.loaded_domain:
            return True

        target = resolve_adapter_path(domain)
        target_str = str(target) if target else None
        if target_str != self.loaded_adapter_path:
            return True
        if target is not None:
            try:
                current_mtime = target.stat().st_mtime
                if current_mtime != self.loaded_adapter_mtime:
                    return True
            except OSError:
                return True
        return False

    def ensure_loaded(self, domain: str = "general") -> bool:
        """Ensure model + latest LoRA adapter for `domain` are mounted in VRAM."""
        if self.model is not None and not self.adapter_needs_reload(domain):
            return True
        if self.model is not None:
            logger.info(f"[LLMEngine] Hot-reloading model for domain='{domain}' / updated adapter.")
            self.close()
        return self.load_model(domain=domain)

    def load_model(self, domain: str = "general") -> bool:
        if Llama is None:
            logger.error(
                f"llama-cpp-python failed to import ({_LLAMA_IMPORT_ERROR or 'not installed'}).\n"
                "pip install llama-cpp-python "
                "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121"
            )
            return False

        if not config.MODEL_PATH.exists():
            logger.error(f"Model not found at: {config.MODEL_PATH}")
            return False

        adapter_path = resolve_adapter_path(domain)
        lora_path = str(adapter_path) if adapter_path else None
        lora_mtime = adapter_path.stat().st_mtime if adapter_path else 0.0

        mmproj_path = resolve_mmproj_path()
        chat_handler = _build_multimodal_chat_handler(mmproj_path) if mmproj_path else None

        logger.info(f"Loading model from {config.MODEL_PATH} (domain={domain}) ...")
        if lora_path:
            logger.info(f"Applying LoRA adapter from {lora_path} ...")
        if chat_handler is not None:
            logger.info(f"Attaching multimodal projector from {mmproj_path} ...")

        try:
            kwargs = {
                "model_path": str(config.MODEL_PATH),
                "lora_path": lora_path,
                "n_ctx": config.CONTEXT_WINDOW,
                "n_gpu_layers": -1,
                "n_batch": 512,
                "f16_kv": True,
                "verbose": False,
            }
            if chat_handler is not None:
                kwargs["chat_handler"] = chat_handler

            self.model = Llama(**kwargs)
            self.loaded_domain = domain
            self.loaded_adapter_path = lora_path
            self.loaded_adapter_mtime = lora_mtime
            self.loaded_mmproj_path = str(mmproj_path) if chat_handler is not None and mmproj_path else None
            self.has_vision = chat_handler is not None
            logger.info("Model loaded into VRAM.")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False

    def build_prompt(
        self,
        user_input: str,
        messages: List[dict],
        memory_context: Optional[str] = None,
        tool_result: Optional[str] = None,
        tool_call_count: int = 0,
        max_tool_calls: int = 4,
        system_prompt: Optional[str] = None,
        rolling_summary: Optional[str] = None,
        image_count: int = 0,
    ) -> str:
        """
        Assemble a Gemma instruction-tuned prompt with sliding-window compression.
        """
        recent_messages, updated_summary = compress_history(
            messages,
            existing_summary=rolling_summary,
        )

        parts: List[str] = []
        for msg in recent_messages:
            role = "user" if msg["role"] == "user" else "model"
            parts.append(f"<start_of_turn>{role}\n{msg['content']}<end_of_turn>")

        active_system_prompt = system_prompt or SYSTEM_PROMPT
        user_content = active_system_prompt

        if updated_summary:
            user_content += f"\n\n[Conversation Summary]\n{updated_summary}\n[/Conversation Summary]"

        if memory_context:
            user_content += f"\n\n[Memory]\n{memory_context}\n[/Memory]"

        if image_count > 0 and not self.has_vision:
            user_content += (
                f"\n\n[Visual Input Note: {image_count} image(s) provided, "
                "but active GGUF has no multimodal mmproj projector loaded.]"
            )

        user_content += f"\n\nUser request: {user_input}"

        if tool_result:
            remaining = max_tool_calls - tool_call_count
            attempts_str = f"{remaining} attempt{'s' if remaining != 1 else ''} remaining"
            user_content += (
                f"\n\n[Tool result - call {tool_call_count}/{max_tool_calls}, {attempts_str}]\n"
                f"{tool_result}\n[/Tool result]\n\n"
                "Now use the tool result above to answer the user request in plain text. "
                "Do not output another tool call unless more info is strictly needed."
            )

        parts.append(f"<start_of_turn>user\n{user_content}<end_of_turn>")
        parts.append("<start_of_turn>model\n")
        return "\n".join(parts)

    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        preset: str = "chat",
        force_json: bool = False,
        images: Optional[List[str]] = None,
    ) -> str:
        if self.model is None:
            logger.warning("Model not loaded. Call load_model() first.")
            return ""

        preset_cfg = config.DECODING_PRESETS.get(preset, config.DECODING_PRESETS["chat"])
        eff_temp = preset_cfg["temperature"] if temperature is None else temperature
        eff_max_tokens = preset_cfg["max_tokens"] if max_tokens is None else max_tokens
        use_gbnf = force_json or (preset in ("classification",) and preset_cfg.get("use_gbnf", False))

        default_stop = ["<end_of_turn>", "\n\nUser:", "\n\nObservation:"]

        # Multimodal path when mmproj chat_handler is active and images were supplied
        if images and self.has_vision and hasattr(self.model, "create_chat_completion"):
            try:
                content_parts: List[dict] = [{"type": "text", "text": prompt}]
                for uri in images:
                    content_parts.append({"type": "image_url", "image_url": {"url": uri}})

                mm_kwargs: dict = {
                    "messages": [{"role": "user", "content": content_parts}],
                    "max_tokens": eff_max_tokens,
                    "temperature": eff_temp,
                    "stop": stop or default_stop,
                }
                if use_gbnf:
                    grammar = self._get_json_grammar()
                    if grammar is not None:
                        mm_kwargs["grammar"] = grammar
                res = self.model.create_chat_completion(**mm_kwargs)
                return res["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                logger.warning(f"[LLMEngine] Multimodal chat completion fell back to text: {exc}")

        try:
            call_kwargs: dict = {
                "max_tokens": eff_max_tokens,
                "stop": stop or default_stop,
                "temperature": eff_temp,
                "echo": False,
            }
            if use_gbnf:
                grammar = self._get_json_grammar()
                if grammar is not None:
                    call_kwargs["grammar"] = grammar

            output = self.model(prompt, **call_kwargs)
            return output["choices"][0]["text"].strip()
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return ""

    def close(self):
        """Explicitly release model from VRAM to ensure clean shutdown."""
        if self.model is not None:
            try:
                self.model.close()
            except Exception:
                pass
            self.model = None
            self.loaded_adapter_path = None
            self.loaded_adapter_mtime = 0.0
            self.has_vision = False
