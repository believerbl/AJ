"""
Unified Entry Point for Augmented Jackdaw (AJ).

Starts the integrated runtime (`AJRuntime` / `AJ Core` HTTP server or CLI)
alongside the background `IdleMonitor` + `VRAMArbiter` so inference and
autonomous QLoRA training share VRAM safely within 4 GB.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading

import config
from core.idle_monitor import start_monitor
from core.runtime import AJRuntime
from core.vram_arbiter import get_vram_arbiter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("AJMain")


def _start_background_watchdog(stop_event: threading.Event, arbiter) -> threading.Thread:
    thread = threading.Thread(
        target=start_monitor,
        kwargs={
            "idle_threshold": config.IDLE_TIMEOUT_SECONDS,
            "arbiter": arbiter,
            "stop_event": stop_event,
        },
        daemon=True,
        name="aj-idle-watchdog",
    )
    thread.start()
    return thread


def run_cli(profile_name: str, with_watchdog: bool = True) -> None:
    arbiter = get_vram_arbiter()
    runtime = AJRuntime(profile_name=profile_name, arbiter=arbiter)
    stop_event = threading.Event()
    if with_watchdog:
        _start_background_watchdog(stop_event, arbiter)

    print("\n" + "=" * 54)
    print(f"Augmented Jackdaw (AJ) online | profile={profile_name}")
    print("Type your message and press Enter. Type 'exit' or 'quit' to stop.")
    print("=" * 54 + "\n")

    session_id = "main-cli"
    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if user_input.lower() in ("exit", "quit", "q"):
                print("Goodbye.")
                break
            if not user_input:
                continue

            res = runtime.run_turn(user_input, session_id=session_id)
            while res.status == "needs_approval" and res.pending_approval:
                req = res.pending_approval
                print("\n" + "=" * 60)
                print(f"[AJ] Tool '{req.tool}' requires approval (risk={req.risk_level}):")
                print(f"  Reason: {req.reason}")
                print(f"  >>> {req.command}")
                print("=" * 60)
                choice = input("Approve? [Y/n]: ").strip().lower()
                res = runtime.resume_approval(
                    session_id=session_id,
                    approval_id=req.approval_id,
                    approved=choice in ("", "y", "yes"),
                )

            if res.response:
                print(f"\nAJ: {res.response}\n")
    finally:
        stop_event.set()
        runtime.shutdown()


def run_server(profile_name: str, host: str, port: int, with_watchdog: bool = True) -> None:
    import uvicorn
    from core.server import create_app

    arbiter = get_vram_arbiter()
    runtime = AJRuntime(profile_name=profile_name, arbiter=arbiter)
    stop_event = threading.Event()
    if with_watchdog:
        _start_background_watchdog(stop_event, arbiter)

    app = create_app(runtime=runtime)
    try:
        uvicorn.run(app, host=host, port=port, log_level="info")
    finally:
        stop_event.set()
        runtime.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Augmented Jackdaw (AJ) Unified Runtime")
    parser.add_argument("--mode", choices=("cli", "server"), default="cli")
    parser.add_argument("--profile", default="general")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-watchdog", action="store_true")
    args = parser.parse_args()

    if args.mode == "server":
        run_server(args.profile, args.host, args.port, with_watchdog=not args.no_watchdog)
    else:
        run_cli(args.profile, with_watchdog=not args.no_watchdog)


if __name__ == "__main__":
    main()
