import logging
import os
import subprocess
import sys
import tempfile

from tools.guardrails import analyze_os_command

logger = logging.getLogger(__name__)


def run_os_control(command: str, timeout: int = 15) -> str:
    """
    Execute a shell command (or a block of Python code) safely.
    Designed to be called by tool_node with the flat schema:
        {"tool": "os_control", "input": "<command or python code>"}

    - Enforces guardrail blocklist via analyze_os_command before execution.
    - Python scripts run via sys.executable (active venv) inside a temp .py file.
    - Shell commands on Windows run via PowerShell (-NoProfile -NonInteractive).
    - Hard timeout prevents runaway processes.
    """
    risk = analyze_os_command(command)
    if not risk.allowed:
        return f"Error: {risk.reason}"

    tmp_path = None
    try:
        if risk.is_python_script:
            with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w", encoding="utf-8") as f:
                f.write(command)
                tmp_path = f.name

            logger.info(f"[os_control] running python script via {sys.executable}: {tmp_path}")
            result = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        else:
            logger.info(f"[os_control] running shell command: {command}")
            if os.name == "nt":
                cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            else:
                result = subprocess.run(
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )

        output = result.stdout or ""
        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"

        return output.strip() or "Command executed successfully with no output."

    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout}s."
    except Exception as e:
        logger.error(f"[os_control] failed: {e}")
        return f"Error: {e}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
