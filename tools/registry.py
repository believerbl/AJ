"""
Pluggable Tool Registry for Augmented Jackdaw (AJ).

Allows both standalone AJ tools and host-application domain tools
(e.g., Data Organizer SQLite/archive/proposal tools) to be registered,
filtered by CapabilityMode, and rendered dynamically into system prompts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from tools.guardrails import CapabilityMode, analyze_os_command

ApprovalResult = Tuple[bool, str, str]  # (requires_approval, risk_level, reason)
ApprovalCheckFn = Callable[[str], ApprovalResult]


@dataclass
class ToolSpec:
    name: str
    description: str
    input_example: str
    handler: Callable[[str], str]
    allowed_modes: frozenset[CapabilityMode] = field(
        default_factory=lambda: frozenset({
            CapabilityMode.READ_ONLY,
            CapabilityMode.SANDBOXED_HOST_TOOLS,
            CapabilityMode.FULL_DESKTOP_OPERATOR,
        })
    )
    approval_check: Optional[ApprovalCheckFn] = None

    def check_approval(self, tool_input: str) -> ApprovalResult:
        if self.approval_check is None:
            return (False, "safe", "Tool does not require approval.")
        return self.approval_check(tool_input)


class ToolRegistry:
    """Thread-safe/instance-scoped registry of tools available to an AJ session."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def list_for_mode(self, mode: CapabilityMode) -> List[ToolSpec]:
        return [spec for spec in self._tools.values() if mode in spec.allowed_modes]

    def names_for_mode(self, mode: CapabilityMode) -> List[str]:
        return [spec.name for spec in self.list_for_mode(mode)]

    def format_prompt_lines(self, mode: CapabilityMode) -> str:
        specs = self.list_for_mode(mode)
        if not specs:
            return "No external tools are enabled in this mode. Answer directly in plain text."
        lines = ["To use a tool, output ONLY a single JSON object - nothing else before or after it:"]
        for spec in specs:
            lines.append(f'{{"tool": "{spec.name}", "input": "{spec.input_example}"}}  # {spec.description}')
        return "\n".join(lines)

    def clone_with_extra(self, extra_tools: Iterable[ToolSpec]) -> "ToolRegistry":
        cloned = ToolRegistry()
        for spec in self._tools.values():
            cloned.register(spec)
        for spec in extra_tools:
            cloned.register(spec)
        return cloned


def _os_control_approval_check(command: str) -> ApprovalResult:
    risk = analyze_os_command(command)
    if not risk.allowed:
        return (False, "forbidden", risk.reason)
    return (risk.requires_approval, risk.risk_level, risk.reason)


def create_default_registry(
    *,
    web_search_fn: Callable[[str], str],
    os_control_fn: Callable[[str], str],
    save_memory_fn: Callable[[str], str],
    allow_web_search: bool = True,
) -> ToolRegistry:
    """Build AJ's standard built-in tool registry."""
    registry = ToolRegistry()

    if allow_web_search:
        registry.register(
            ToolSpec(
                name="web_search",
                description="Search the live web via DuckDuckGo",
                input_example="your search query",
                handler=web_search_fn,
                allowed_modes=frozenset({
                    CapabilityMode.READ_ONLY,
                    CapabilityMode.SANDBOXED_HOST_TOOLS,
                    CapabilityMode.FULL_DESKTOP_OPERATOR,
                }),
            )
        )

    registry.register(
        ToolSpec(
            name="os_control",
            description="Run a shell command or Python script on the host OS",
            input_example="shell command or python script",
            handler=os_control_fn,
            allowed_modes=frozenset({CapabilityMode.FULL_DESKTOP_OPERATOR}),
            approval_check=_os_control_approval_check,
        )
    )

    registry.register(
        ToolSpec(
            name="save_memory",
            description="Save a durable fact into long-term vector memory",
            input_example="a fact worth remembering long-term",
            handler=save_memory_fn,
            allowed_modes=frozenset({
                CapabilityMode.SANDBOXED_HOST_TOOLS,
                CapabilityMode.FULL_DESKTOP_OPERATOR,
            }),
        )
    )

    return registry
