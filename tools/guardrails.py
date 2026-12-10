"""
Execution Guardrails & Capability Tiers for Augmented Jackdaw (AJ).

Replaces brittle substring/prefix checks with:
1. CapabilityMode tiers (read_only, sandboxed_host_tools, full_desktop_operator)
2. Strict shell chaining/redirection/obfuscation detection
3. Python AST inspection for script payloads
4. Structured JSONL execution audit logging
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

import config

logger = logging.getLogger(__name__)


class CapabilityMode(str, Enum):
    READ_ONLY = "read_only"
    SANDBOXED_HOST_TOOLS = "sandboxed_host_tools"
    FULL_DESKTOP_OPERATOR = "full_desktop_operator"


@dataclass(frozen=True)
class CommandRisk:
    allowed: bool
    requires_approval: bool
    risk_level: str  # "safe" | "moderate" | "high" | "forbidden"
    reason: str
    is_python_script: bool = False


# Strictly read-only commands allowed without chaining or redirection
SAFE_COMMANDS = frozenset({
    "dir", "echo", "type", "ls", "pwd", "whoami",
    "hostname", "date", "time", "ver", "systeminfo",
    "ipconfig", "ping", "tracert", "netstat",
    "python --version", "pip list",
})

# Commands/patterns blocked unconditionally regardless of approval
FORBIDDEN_PATTERNS = (
    r"\bformat\b",
    r"\bdel\s+/s\b",
    r"\brmdir\s+/s\b",
    r"\brd\s+/s\b",
    r"\brm\s+-rf\b",
    r"\bshutdown\b",
    r"\brestart-computer\b",
    r"\bstop-computer\b",
    r"\bformat-volume\b",
    r"\bclear-disk\b",
    r"\bbcdedit\b",
    r"\bcipher\s+/w\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\breg\s+delete\b",
)

# Shell operators that break simple prefix-based read-only guarantees
CHAIN_OR_REDIRECT_RE = re.compile(r"(;|&&|\|\||\||`|\$\(|>>?|<<?)")

# PowerShell encoded/dynamic execution or destructive cmdlets
POWERSHELL_RISKY_RE = re.compile(
    r"(-encodedcommand|-enc\b|\biex\b|invoke-expression|remove-item|\bri\b|"
    r"\bdel\b|\berase\b|clear-content|set-content|out-file|move-item|"
    r"rename-item|stop-process|\bkill\b|set-executionpolicy|start-process)",
    re.IGNORECASE,
)

# Python AST dangerous modules and attribute calls
PYTHON_RISKY_MODULES = frozenset({"subprocess", "ctypes", "winreg", "shutil", "socket"})
PYTHON_RISKY_CALLS = frozenset({
    "os.remove", "os.unlink", "os.rmdir", "os.removedirs", "os.rename", "os.replace",
    "os.system", "os.popen", "os.kill",
    "shutil.rmtree", "shutil.move", "shutil.copy", "shutil.copytree",
    "subprocess.run", "subprocess.Popen", "subprocess.call",
    "eval", "exec", "__import__",
})
PYTHON_RISKY_METHODS = frozenset({"unlink", "rmdir", "rmtree", "write_text", "write_bytes"})


def _is_python_script(command: str) -> bool:
    stripped = command.strip()
    return "\n" in stripped or bool(re.search(r"^\s*(import|from)\s+\w+", stripped, re.MULTILINE))


def _inspect_python_ast(script: str) -> tuple[list[str], bool]:
    """
    Inspect Python source using ast.parse.
    Returns (risk_findings, syntax_valid).
    """
    try:
        tree = ast.parse(script)
    except SyntaxError as exc:
        return [f"Python syntax error: {exc.msg}"], False

    findings: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in PYTHON_RISKY_MODULES:
                    findings.append(f"imports '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in PYTHON_RISKY_MODULES:
                    findings.append(f"imports from '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in PYTHON_RISKY_CALLS:
                    findings.append(f"calls '{node.func.id}()'")
                elif node.func.id == "open":
                    # Flag write/append/exclusive modes
                    mode = None
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                        mode = str(node.args[1].value)
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                            mode = str(kw.value.value)
                    if mode and any(ch in mode for ch in ("w", "a", "x", "+")):
                        findings.append(f"opens file with write mode '{mode}'")
            elif isinstance(node.func, ast.Attribute):
                method = node.func.attr
                if isinstance(node.func.value, ast.Name):
                    dotted = f"{node.func.value.id}.{method}"
                    if dotted in PYTHON_RISKY_CALLS:
                        findings.append(f"calls '{dotted}()'")
                if method in PYTHON_RISKY_METHODS:
                    findings.append(f"invokes '.{method}()'")

    return sorted(set(findings)), True


def analyze_os_command(command: str) -> CommandRisk:
    """
    Classify an os_control payload without relying on naive prefix checks.
    """
    stripped = (command or "").strip()
    if not stripped:
        return CommandRisk(False, False, "forbidden", "Empty command.")

    lowered = stripped.lower()
    for pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, lowered):
            return CommandRisk(
                allowed=False,
                requires_approval=False,
                risk_level="forbidden",
                reason=f"Blocked by forbidden command pattern: {pattern}",
            )

    if _is_python_script(stripped):
        findings, valid = _inspect_python_ast(stripped)
        if not valid:
            return CommandRisk(
                allowed=True,
                requires_approval=True,
                risk_level="high",
                reason="; ".join(findings),
                is_python_script=True,
            )
        if findings:
            return CommandRisk(
                allowed=True,
                requires_approval=True,
                risk_level="high",
                reason="Python script " + ", ".join(findings),
                is_python_script=True,
            )
        return CommandRisk(
            allowed=True,
            requires_approval=True,
            risk_level="moderate",
            reason="Python script execution always requires human approval.",
            is_python_script=True,
        )

    # Reject chained, piped, subshell, redirected, or obfuscated commands from auto-approval
    if CHAIN_OR_REDIRECT_RE.search(stripped):
        return CommandRisk(
            allowed=True,
            requires_approval=True,
            risk_level="high",
            reason="Command uses shell chaining, piping, subshell, or redirection.",
        )

    if POWERSHELL_RISKY_RE.search(stripped):
        return CommandRisk(
            allowed=True,
            requires_approval=True,
            risk_level="high",
            reason="Command invokes state-changing or dynamic PowerShell cmdlet/flag.",
        )

    # Strict safe-command matching (exact match or single-command arguments only)
    for safe in SAFE_COMMANDS:
        if lowered == safe or lowered.startswith(safe + " "):
            return CommandRisk(
                allowed=True,
                requires_approval=False,
                risk_level="safe",
                reason=f"Read-only command '{safe}' with no chaining or redirection.",
            )

    return CommandRisk(
        allowed=True,
        requires_approval=True,
        risk_level="moderate",
        reason="Non-whitelisted shell command requires human approval.",
    )


def audit_execution(
    *,
    profile_name: str,
    capability_mode: str,
    tool_name: str,
    tool_input: str,
    decision: str,
    reason: str = "",
    risk_level: str = "safe",
) -> None:
    """Append a structured audit record to logs/execution_audit.jsonl."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "profile": profile_name,
        "capability_mode": capability_mode,
        "tool": tool_name,
        "input_preview": tool_input[:240],
        "input_sha256": hashlib.sha256(tool_input.encode("utf-8", errors="ignore")).hexdigest(),
        "decision": decision,
        "risk_level": risk_level,
        "reason": reason,
    }
    try:
        config.AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(config.AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning(f"[guardrails] failed to write audit log: {exc}")
