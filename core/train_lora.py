"""
AJ LoRA Trainer — Phase 7+ Engine

Domain-scoped 4-bit NF4 QLoRA fine-tuning designed for a strict 4 GB VRAM budget
(RTX 2050) with:
- Outcome filtering (skips `rejected` and malformed turns via training_logger.is_record_trainable)
- Domain isolation (general vs. storage_organizer datasets, cursors, and adapters)
- VRAMArbiter lease acquisition & clean release
- Automatic GGUF conversion + Adapter Evaluation & Rollback Gate
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import config
from core.adapter_eval import backup_existing_adapter, evaluate_adapter, rollback_adapter
from core.training_logger import is_record_trainable
from core.vram_arbiter import get_vram_arbiter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LoRATrainer")


def _read_cursor(domain: str = "general") -> int:
    path = config.get_domain_cursor_path(domain)
    if not path.exists():
        return 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(json.load(f).get("cursor", 0))
    except Exception:
        return 0


def _write_cursor(new_cursor: int, domain: str = "general") -> None:
    path = config.get_domain_cursor_path(domain)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cursor": new_cursor,
                "domain": domain,
                "last_trained": datetime.now(timezone.utc).isoformat(),
            },
            f,
        )


def count_trainable_examples(domain: str = "general") -> Tuple[int, int]:
    """
    Count total raw lines and trainable (non-rejected, valid) examples past the cursor.
    Returns (total_lines, trainable_past_cursor).
    """
    path = config.get_domain_dataset_path(domain)
    if not path.exists():
        return 0, 0

    cursor = _read_cursor(domain)
    total = 0
    trainable_new = 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            for i, raw in enumerate(f):
                line = raw.strip()
                if not line:
                    continue
                total = i + 1
                if i < cursor:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if is_record_trainable(rec):
                    trainable_new += 1
    except Exception:
        return 0, 0
    return total, trainable_new


def load_chunk(domain: str = "general") -> Tuple[list[dict], int]:
    """
    Read up to TRAINING_CHUNK_SIZE valid, non-rejected examples past the cursor.
    Returns (chunk_records, next_line_cursor).
    If fewer than TRAINING_CHUNK_SIZE trainable records exist, returns ([], cursor).
    """
    path = config.get_domain_dataset_path(domain)
    cursor = _read_cursor(domain)
    if not path.exists():
        logger.error(f"Dataset not found for domain='{domain}': {path}")
        return [], cursor

    chunk_size = config.TRAINING_CHUNK_SIZE
    chunk: list[dict] = []
    last_line_idx = cursor

    with open(path, "r", encoding="utf-8") as f:
        for i, raw in enumerate(f):
            if i < cursor:
                continue
            last_line_idx = i + 1
            line = raw.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue

            if not is_record_trainable(record):
                continue

            record.pop("_meta", None)
            chunk.append(record)
            if len(chunk) >= chunk_size:
                break

    if len(chunk) < chunk_size:
        logger.info(
            f"[{domain}] Only {len(chunk)} trainable examples past cursor={cursor} "
            f"(need {chunk_size}). Will retry next idle window."
        )
        return [], cursor

    logger.info(f"[{domain}] Loaded {len(chunk)} trainable examples (cursor {cursor} -> {last_line_idx})")
    return chunk, last_line_idx


def _convert_peft_to_gguf(adapter_dir: Path) -> Path:
    llama_cpp_dir = Path(__file__).parent.parent / "tools" / "llama.cpp"
    if not llama_cpp_dir.exists():
        logger.info("Cloning llama.cpp for GGUF conversion script...")
        subprocess.run(
            ["git", "clone", "https://github.com/ggerganov/llama.cpp.git", str(llama_cpp_dir)],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(llama_cpp_dir / "requirements.txt")],
            check=True,
        )

    convert_script = llama_cpp_dir / "convert_lora_to_gguf.py"
    gguf_out = adapter_dir / "adapter_model.gguf"
    subprocess.run(
        [sys.executable, str(convert_script), str(adapter_dir), "--outfile", str(gguf_out)],
        check=True,
    )
    return gguf_out


def run_training(domain: str = "general", skip_live_eval: bool = False) -> bool:
    logger.info("=" * 55)
    logger.info(f"AJ LoRA Training Run | domain={domain}")
    logger.info(f"Chunk size : {config.TRAINING_CHUNK_SIZE}")
    logger.info(f"LoRA r     : {config.LORA_R}")
    logger.info("=" * 55)

    chunk, next_cursor = load_chunk(domain=domain)
    if not chunk:
        logger.info("No full trainable chunk available. Exiting.")
        return True

    arbiter = get_vram_arbiter()
    if not arbiter.acquire_training(domain=domain):
        logger.warning("Could not acquire VRAM training lease (inference busy). Aborting.")
        return False

    try:
        try:
            import torch
            from datasets import Dataset
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
        except ImportError as e:
            logger.error(f"Missing training dependency: {e}")
            return False

        if not torch.cuda.is_available():
            logger.error("CUDA is not available in PyTorch. 4-bit QLoRA training requires CUDA.")
            return False

        base_model_id = config.TRAINING_BASE_MODEL
        adapter_dir = config.get_domain_adapter_dir(domain)
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

        logger.info(f"Loading base model: {base_model_id}")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        tokenizer = AutoTokenizer.from_pretrained(base_model_id, token=hf_token)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            device_map="auto",
            token=hf_token,
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            r=config.LORA_R,
            lora_alpha=config.LORA_R * 2,
            target_modules=config.LORA_TARGET_MODULES,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        def format_example(example: dict) -> str:
            parts = []
            for msg in example.get("messages", []):
                role = "user" if msg["role"] == "user" else "model"
                parts.append(f"<start_of_turn>{role}\n{msg['content']}<end_of_turn>")
            return "\n".join(parts)

        texts = [format_example(ex) for ex in chunk]
        tokenised = tokenizer(
            texts,
            truncation=True,
            max_length=config.TRAINING_MAX_LENGTH,
            padding="max_length",
            return_tensors="pt",
        )
        tokenised["labels"] = tokenised["input_ids"].clone()
        dataset = Dataset.from_dict({k: v.tolist() for k, v in tokenised.items()})

        args = TrainingArguments(
            output_dir=str(adapter_dir),
            per_device_train_batch_size=config.TRAINING_BATCH_SIZE,
            gradient_accumulation_steps=8,
            num_train_epochs=1,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=1,
            save_strategy="no",
            optim="paged_adamw_8bit",
            report_to="none",
        )

        trainer = Trainer(model=model, args=args, train_dataset=dataset)
        logger.info("Training started...")
        trainer.train()
        logger.info("Training complete.")

        backup_path = backup_existing_adapter(domain=domain)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        logger.info(f"PEFT LoRA adapter saved to {adapter_dir}")

        # Release training model from VRAM before running GGUF eval probes
        del trainer
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            gguf_out = _convert_peft_to_gguf(adapter_dir)
            logger.info(f"Converted LoRA to GGUF: {gguf_out}")
        except subprocess.CalledProcessError as exc:
            logger.error(f"Failed to convert LoRA to GGUF: {exc}")
            rollback_adapter(domain=domain, backup_path=backup_path)
            return False

        eval_result = evaluate_adapter(
            gguf_out,
            domain=domain,
            backup_path=backup_path,
            run_live_probes=not skip_live_eval,
        )
        if not eval_result.passed:
            logger.error(f"Adapter evaluation failed: {eval_result.reason} (rolled_back={eval_result.rolled_back})")
            return False

        _write_cursor(next_cursor, domain=domain)
        logger.info(f"[{domain}] Cursor advanced -> {next_cursor}. Evaluation: {eval_result.reason}")
        return True
    finally:
        arbiter.release("training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AJ QLoRA Trainer")
    parser.add_argument("--domain", default="general")
    parser.add_argument("--skip-live-eval", action="store_true")
    args = parser.parse_args()
    ok = run_training(domain=args.domain, skip_live_eval=args.skip_live_eval)
    sys.exit(0 if ok else 1)
