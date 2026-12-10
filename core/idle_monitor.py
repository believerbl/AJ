"""
AJ Idle Monitor — Phase 7+ Watchdog

Monitors Windows keyboard/mouse inactivity (`GetLastInputInfo`) AND
coordinates with `VRAMArbiter`:
- Evicts idle inference engine from VRAM (`arbiter.evict_if_idle()`).
- Scans all configured training domains (`general`, `storage_organizer`, etc.).
- Acquires the VRAM training lease before spawning `core.train_lora --domain <d>`.
- Immediately terminates active training (`SIGTERM` -> `SIGKILL`) on user input
  and releases the VRAM lease.
"""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Iterable, Optional

import config
from core.train_lora import count_trainable_examples
from core.vram_arbiter import VRAMArbiter, get_vram_arbiter

LOG_DIR = config.LOG_DIR
LOG_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_LOG = LOG_DIR / "training_process.log"
IDLE_LOG = LOG_DIR / "idle_monitor.log"

logger = logging.getLogger("IdleMonitor")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _fh = logging.FileHandler(str(IDLE_LOG), encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(_fh)

    _console = logging.StreamHandler()
    _console.setLevel(logging.INFO)
    _console.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
    logger.addHandler(_console)


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def get_idle_seconds() -> float:
    """Returns how long the system has been idle (no keyboard/mouse) in seconds."""
    if sys.platform != "win32":
        return 0.0
    info = _LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(info)
    if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        elapsed_ms = ctypes.windll.kernel32.GetTickCount() - info.dwTime
        return max(0.0, elapsed_ms / 1000.0)
    return 0.0


def find_ready_domain(domains: Iterable[str] = ("general", "storage_organizer")) -> tuple[Optional[str], int]:
    """Return the first domain with >= TRAINING_CHUNK_SIZE trainable new examples."""
    max_seen = 0
    for domain in domains:
        _, new_count = count_trainable_examples(domain=domain)
        max_seen = max(max_seen, new_count)
        if new_count >= config.TRAINING_CHUNK_SIZE:
            return domain, new_count
    return None, max_seen


def start_monitor(
    idle_threshold: Optional[int] = None,
    domains: Iterable[str] = ("general", "storage_organizer"),
    arbiter: Optional[VRAMArbiter] = None,
    stop_event: Optional[threading.Event] = None,
):
    """
    Poll every 2 seconds. Evict idle inference, launch QLoRA when idle + chunk ready,
    and kill training immediately when user activity returns.
    """
    threshold = config.IDLE_TIMEOUT_SECONDS if idle_threshold is None else idle_threshold
    active_arbiter = arbiter or get_vram_arbiter()
    logger.info(
        f"AJ Idle Monitor started | threshold={threshold}s | "
        f"chunk={config.TRAINING_CHUNK_SIZE} | domains={list(domains)}"
    )

    training_proc: Optional[subprocess.Popen] = None
    active_domain: Optional[str] = None
    last_failure_time: float = 0.0
    cooldown_on_error: int = 300
    was_idle: bool = False

    def _abort_training(reason: str) -> None:
        nonlocal training_proc, active_domain
        if training_proc is not None:
            logger.warning(f"{reason} - aborting training to free VRAM")
            training_proc.terminate()
            try:
                training_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                training_proc.kill()
            training_proc = None
            active_domain = None
            active_arbiter.release("training")

    active_arbiter.register_training_preemptor(lambda: _abort_training("Inference request preempted training"))

    try:
        while not (stop_event and stop_event.is_set()):
            idle_sec = get_idle_seconds()

            # Periodically evict idle inference engine to keep VRAM free
            if training_proc is None:
                active_arbiter.evict_if_idle()

            if idle_sec >= 60.0:
                was_idle = True

            # 1. Launch training when idle & a domain chunk is ready
            if idle_sec >= threshold and training_proc is None:
                if (time.time() - last_failure_time) >= cooldown_on_error:
                    ready_domain, count = find_ready_domain(domains)
                    if ready_domain:
                        if active_arbiter.acquire_training(domain=ready_domain):
                            logger.info(
                                f"Idle {idle_sec:.0f}s | domain='{ready_domain}' has {count} trainable examples "
                                f"(>= {config.TRAINING_CHUNK_SIZE}) -> launching trainer"
                            )
                            with open(TRAINING_LOG, "a", encoding="utf-8") as lf:
                                lf.write(f"\n{'='*55}\n")
                                lf.write(f"TRAINING RUN ({ready_domain}) - {datetime.now().isoformat()}\n")
                                lf.write(f"{'='*55}\n")
                            log_fp = open(TRAINING_LOG, "a", encoding="utf-8")
                            training_proc = subprocess.Popen(
                                [sys.executable, "-m", "core.train_lora", "--domain", ready_domain],
                                stdout=log_fp,
                                stderr=subprocess.STDOUT,
                            )
                            active_domain = ready_domain

            # 2. User activity detected -> abort training immediately
            elif idle_sec < 5.0:
                if training_proc is not None:
                    _abort_training(f"User activity detected (idle={idle_sec:.1f}s)")
                    was_idle = False
                elif was_idle:
                    logger.info(f"User presence detected (idle reset to {idle_sec:.1f}s).")
                    was_idle = False

            # 3. Monitor trainer subprocess exit
            if training_proc is not None and training_proc.poll() is not None:
                rc = training_proc.returncode
                active_arbiter.release("training")
                if rc == 0:
                    logger.info(f"Training chunk ({active_domain}) completed successfully (exit 0).")
                else:
                    logger.error(f"Trainer ({active_domain}) exited with code {rc}. Cooldown {cooldown_on_error}s.")
                    last_failure_time = time.time()
                training_proc = None
                active_domain = None

            time.sleep(2)
    except KeyboardInterrupt:
        logger.info("Idle monitor stopped by user.")
    finally:
        if training_proc is not None:
            _abort_training("Idle monitor shutting down")


if __name__ == "__main__":
    start_monitor()
