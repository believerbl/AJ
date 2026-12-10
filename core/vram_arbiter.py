"""
4 GB VRAM Lease Arbiter for Augmented Jackdaw (AJ).

Coordinates exclusive GPU VRAM ownership between interactive GGUF inference
and background 4-bit QLoRA training on constrained GPUs (e.g. RTX 2050 4 GB).
Supports both in-process eviction callbacks and cross-process lease tracking
via data/vram_lease.json.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import config

logger = logging.getLogger(__name__)


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


@dataclass
class VRAMLeaseStatus:
    state: str  # "idle" | "inference" | "training"
    holder_pid: Optional[int]
    domain: str
    updated_at: float
    last_inference_at: float


class VRAMArbiter:
    """
    Central VRAM lifecycle manager.
    Ensures inference and QLoRA training never fight over the same 4 GB VRAM.
    """

    def __init__(self, lease_file: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._lease_file = lease_file or config.VRAM_LEASE_FILE
        self._state = "idle"
        self._domain = "general"
        self._last_inference_at = 0.0
        self._evict_inference_cb: Optional[Callable[[], None]] = None
        self._preempt_training_cb: Optional[Callable[[], None]] = None

    def register_inference_evictor(self, cb: Callable[[], None]) -> None:
        with self._lock:
            self._evict_inference_cb = cb

    def register_training_preemptor(self, cb: Callable[[], None]) -> None:
        with self._lock:
            self._preempt_training_cb = cb

    def _write_lease(self, state: str, domain: str, pid: Optional[int]) -> None:
        payload = {
            "state": state,
            "holder_pid": pid,
            "domain": domain,
            "updated_at": time.time(),
            "updated_iso": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self._lease_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._lease_file, "w", encoding="utf-8") as f:
                json.dump(payload, f)
        except Exception as exc:
            logger.warning(f"[VRAMArbiter] failed to persist lease: {exc}")

    def read_external_lease(self) -> dict:
        if not self._lease_file.exists():
            return {"state": "idle", "holder_pid": None, "domain": "general", "updated_at": 0.0}
        try:
            with open(self._lease_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            pid = data.get("holder_pid")
            if data.get("state") in ("inference", "training") and pid and pid != os.getpid():
                if not _pid_alive(pid):
                    return {"state": "idle", "holder_pid": None, "domain": "general", "updated_at": 0.0}
            return data
        except Exception:
            return {"state": "idle", "holder_pid": None, "domain": "general", "updated_at": 0.0}

    def acquire_inference(self, domain: str = "general") -> bool:
        """
        Acquire VRAM for interactive inference, preempting active training if registered.
        """
        with self._lock:
            ext = self.read_external_lease()
            if ext.get("state") == "training" and ext.get("holder_pid") != os.getpid():
                if self._preempt_training_cb is not None:
                    logger.info("[VRAMArbiter] Preempting active training for incoming inference.")
                    self._preempt_training_cb()
                else:
                    logger.warning("[VRAMArbiter] External training process holds VRAM lease.")
                    return False

            if self._state == "training" and self._preempt_training_cb is not None:
                self._preempt_training_cb()

            self._state = "inference"
            self._domain = domain
            self._last_inference_at = time.time()
            self._write_lease("inference", domain, os.getpid())
            return True

    def touch_inference(self, domain: Optional[str] = None) -> None:
        with self._lock:
            self._last_inference_at = time.time()
            if domain:
                self._domain = domain

    def evict_inference(self, reason: str = "manual") -> None:
        """Release the resident inference engine from VRAM immediately."""
        with self._lock:
            if self._evict_inference_cb is not None:
                logger.info(f"[VRAMArbiter] Evicting inference engine from VRAM ({reason}).")
                try:
                    self._evict_inference_cb()
                except Exception as exc:
                    logger.warning(f"[VRAMArbiter] eviction callback error: {exc}")
            gc.collect()
            if self._state == "inference":
                self._state = "idle"
                self._write_lease("idle", self._domain, None)

    def evict_if_idle(self, idle_seconds: Optional[int] = None) -> bool:
        """Evict inference engine if idle past INFERENCE_IDLE_EVICT_SECONDS."""
        threshold = config.INFERENCE_IDLE_EVICT_SECONDS if idle_seconds is None else idle_seconds
        with self._lock:
            if self._state != "inference" or self._last_inference_at <= 0:
                return False
            if (time.time() - self._last_inference_at) >= threshold:
                self.evict_inference(reason=f"idle>{threshold}s")
                return True
            return False

    def acquire_training(self, domain: str = "general") -> bool:
        """
        Ensure inference VRAM is freed before acquiring the training lease.
        """
        with self._lock:
            self.evict_inference(reason="pre_training_yield")
            ext = self.read_external_lease()
            if ext.get("state") == "inference" and ext.get("holder_pid") not in (None, os.getpid()):
                logger.warning(
                    f"[VRAMArbiter] Another process (PID {ext.get('holder_pid')}) holds inference VRAM."
                )
                return False
            self._state = "training"
            self._domain = domain
            self._write_lease("training", domain, os.getpid())
            return True

    def release(self, expected_state: Optional[str] = None) -> None:
        with self._lock:
            if expected_state is None or self._state == expected_state:
                self._state = "idle"
                self._write_lease("idle", self._domain, None)

    def status(self) -> VRAMLeaseStatus:
        with self._lock:
            return VRAMLeaseStatus(
                state=self._state,
                holder_pid=os.getpid() if self._state != "idle" else None,
                domain=self._domain,
                updated_at=time.time(),
                last_inference_at=self._last_inference_at,
            )


# Shared process-wide arbiter instance
_GLOBAL_ARBITER = VRAMArbiter()


def get_vram_arbiter() -> VRAMArbiter:
    return _GLOBAL_ARBITER
