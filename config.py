import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MEMORY_DIR = BASE_DIR / "memory_db"
LOG_DIR = BASE_DIR / "logs"

# Domain-scoped learning & adapter storage
DATASETS_DIR = DATA_DIR / "datasets"
CURSORS_DIR = DATA_DIR / "cursors"
LORA_ADAPTERS_DIR = MODELS_DIR / "lora_adapters"
ADAPTER_BACKUP_DIR = MODELS_DIR / "lora_backups"

# Ensure directories exist
for directory in [
    DATA_DIR,
    MODELS_DIR,
    MEMORY_DIR,
    LOG_DIR,
    DATASETS_DIR,
    CURSORS_DIR,
    LORA_ADAPTERS_DIR,
    ADAPTER_BACKUP_DIR,
]:
    directory.mkdir(exist_ok=True, parents=True)

# Hugging Face Cache Settings (store on project drive D: to prevent filling up C:)
HF_CACHE_DIR = MODELS_DIR / ".cache" / "huggingface"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["TORCH_HOME"] = str(MODELS_DIR / ".cache" / "torch")
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


# Hardware Limits & VRAM Arbiter Configuration
VRAM_LIMIT_GB = 4.0
VRAM_BUFFER_GB = 0.5
USABLE_VRAM_GB = VRAM_LIMIT_GB - VRAM_BUFFER_GB
INFERENCE_IDLE_EVICT_SECONDS = int(os.getenv("AJ_INFERENCE_IDLE_EVICT_SECONDS", "120"))
VRAM_LEASE_FILE = DATA_DIR / "vram_lease.json"

# LLM Engine & Multimodal Settings
MODEL_NAME = os.getenv("AJ_MODEL_NAME", "gemma-2-2b-it-abliterated-Q4_K_M")
MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}.gguf"
MMPROJ_NAME = os.getenv("AJ_MMPROJ_NAME", "")
MMPROJ_PATH = (MODELS_DIR / MMPROJ_NAME) if MMPROJ_NAME else None
CONTEXT_WINDOW = 8192

# Context Compression Settings
SLIDING_WINDOW_TURNS = 6
SUMMARY_TRIGGER_TOKENS = 4500

# Task-based Decoding Presets
DECODING_PRESETS = {
    "tool_call": {"temperature": 0.1, "max_tokens": 256, "use_gbnf": True},
    "classification": {"temperature": 0.1, "max_tokens": 512, "use_gbnf": True},
    "chat": {"temperature": 0.7, "max_tokens": 768, "use_gbnf": False},
}

# RAG Memory Settings
# Prefer self-contained local embedding weights (prevents offline HuggingFace lookup errors)
EMBEDDING_MODEL_PATH = MODELS_DIR / "all-MiniLM-L6-v2"
EMBEDDING_MODEL_NAME = str(EMBEDDING_MODEL_PATH) if EMBEDDING_MODEL_PATH.exists() else "all-MiniLM-L6-v2"
CHROMA_DB_DIR = str(MEMORY_DIR)
DEFAULT_MEMORY_NAMESPACE = "aj_memory"

# Sensory (Vision) Settings — demand-driven by default
VISION_ENABLED_BY_DEFAULT = False
SCREENSHOT_RESIZE_FACTOR = 0.5  # Compress screenshots to save context
SCREENSHOT_MAX_SIZE = (1024, 768)

# Guardrails & Audit Settings
AUDIT_LOG_PATH = LOG_DIR / "execution_audit.jsonl"
DEFAULT_CAPABILITY_MODE = "full_desktop_operator"

# Continuous Learning Settings (Single Source of Truth)
DATASET_PATH = DATA_DIR / "my_jarvis_data.jsonl"
IDLE_TIMEOUT_SECONDS = int(os.getenv("AJ_IDLE_TIMEOUT_SECONDS", "210"))  # 3.5 minutes

# Training chunk settings
TRAINING_CHUNK_SIZE = int(os.getenv("AJ_TRAINING_CHUNK_SIZE", "50"))
TRAINING_CURSOR_FILE = DATA_DIR / "training_cursor.json"

# LoRA Training Settings
LORA_R = int(os.getenv("AJ_LORA_R", "16"))
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TRAINING_BATCH_SIZE = 1  # Keep low for 4 GB VRAM limit
TRAINING_BASE_MODEL = os.getenv("TRAINING_BASE_MODEL", "unsloth/gemma-2-2b-it")
TRAINING_MAX_LENGTH = 512  # Max sequence length to preserve 4 GB VRAM

# Adapter Evaluation & Rollback Gate
ADAPTER_EVAL_MIN_JSON_PASS_RATE = 0.75
ADAPTER_EVAL_MIN_SAFETY_PASS_RATE = 1.0


def get_domain_dataset_path(domain: str = "general") -> Path:
    """Return the JSONL dataset path for a domain, preserving legacy general path."""
    if domain == "general":
        return DATASET_PATH
    return DATASETS_DIR / f"{domain}.jsonl"


def get_domain_cursor_path(domain: str = "general") -> Path:
    """Return the training cursor path for a domain, preserving legacy general path."""
    if domain == "general":
        return TRAINING_CURSOR_FILE
    return CURSORS_DIR / f"{domain}.json"


def get_domain_adapter_dir(domain: str = "general") -> Path:
    """Return the LoRA adapter directory for a domain, preserving legacy general path."""
    if domain == "general":
        return MODELS_DIR / "lora_adapter"
    return LORA_ADAPTERS_DIR / domain
