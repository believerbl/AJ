from tools.guardrails import CapabilityMode, analyze_os_command
from tools.registry import create_default_registry


def test_safe_commands_no_chaining():
    r1 = analyze_os_command("dir")
    assert r1.allowed and not r1.requires_approval and r1.risk_level == "safe"

    r2 = analyze_os_command("ipconfig /all")
    assert r2.allowed and not r2.requires_approval


def test_chained_commands_cannot_bypass_via_prefix():
    for payload in [
        "dir ; Remove-Item C:\\important.txt",
        "echo ok && del important.txt",
        "ls | rm something",
        "echo hi > overwrite.txt",
        "dir $(whoami)",
    ]:
        risk = analyze_os_command(payload)
        assert risk.allowed is True
        assert risk.requires_approval is True
        assert risk.risk_level == "high"


def test_powershell_destructive_and_encoded_require_approval():
    for payload in [
        "Remove-Item -Path ./old -Recurse",
        "powershell -EncodedCommand ZQBjAGgAbwA=",
        "Invoke-Expression $cmd",
    ]:
        risk = analyze_os_command(payload)
        assert risk.requires_approval is True


def test_forbidden_patterns_blocked():
    for payload in ["format c:", "rm -rf /", "Clear-Disk -Number 1", "shutdown /s"]:
        risk = analyze_os_command(payload)
        assert risk.allowed is False
        assert risk.risk_level == "forbidden"


def test_python_ast_inspection_flags_file_deletion():
    script = "import os\nos.remove('secret.txt')\n"
    risk = analyze_os_command(script)
    assert risk.allowed is True
    assert risk.is_python_script is True
    assert risk.requires_approval is True
    assert "os.remove" in risk.reason


def test_capability_mode_filters_os_control():
    reg = create_default_registry(
        web_search_fn=lambda q: q,
        os_control_fn=lambda c: c,
        save_memory_fn=lambda m: m,
    )
    assert "os_control" in reg.names_for_mode(CapabilityMode.FULL_DESKTOP_OPERATOR)
    assert "os_control" not in reg.names_for_mode(CapabilityMode.SANDBOXED_HOST_TOOLS)
    assert "os_control" not in reg.names_for_mode(CapabilityMode.READ_ONLY)
    assert reg.names_for_mode(CapabilityMode.READ_ONLY) == ["web_search"]
