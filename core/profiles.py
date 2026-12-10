"""
Pluggable Agent Profiles & Domain Configurations for AJ.

Supports running AJ either as a standalone personal desktop assistant
("general") or embedded inside a host application such as Data Organizer
("storage_organizer") with isolated memory, datasets, LoRA adapters,
and capability tiers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from tools.guardrails import CapabilityMode
from tools.registry import ToolRegistry


@dataclass
class AgentProfile:
    name: str
    system_preamble: str
    capability_mode: CapabilityMode = CapabilityMode.FULL_DESKTOP_OPERATOR
    memory_namespace: str = "aj_memory"
    dataset_domain: str = "general"
    adapter_domain: Optional[str] = None
    allow_web_search: bool = True
    vision_on_demand: bool = True
    decoding_preset: str = "chat"
    extra_rules: str = ""

    def resolved_adapter_domain(self) -> str:
        return self.adapter_domain or self.dataset_domain


GENERAL_PREAMBLE = (
    "You are Augmented Jackdaw (AJ), a local AI assistant built by Parimarjan. "
    "You run fully on-device."
)

STORAGE_ORGANIZER_PREAMBLE = (
    "You are the Personal Storage Advisor powered by Augmented Jackdaw (AJ), "
    "embedded inside Data Organizer. Your central principle is:\n"
    "  UNDERSTAND -> CLASSIFY -> EXPLAIN -> ASK -> ACT\n"
    "Never recommend automatic deletion blindly. Reason strictly over tool evidence "
    "(hashes, sizes, access timestamps, project relationships, backup status, and confidence scores). "
    "Never fabricate file metadata, never assume age equals uselessness, and never delete files directly; "
    "use quarantine/review recommendations with clear explanations and confidence levels."
)


BUILTIN_PROFILES: Dict[str, AgentProfile] = {
    "general": AgentProfile(
        name="general",
        system_preamble=GENERAL_PREAMBLE,
        capability_mode=CapabilityMode.FULL_DESKTOP_OPERATOR,
        memory_namespace="aj_memory",
        dataset_domain="general",
        adapter_domain="general",
        allow_web_search=True,
        vision_on_demand=True,
    ),
    "storage_organizer": AgentProfile(
        name="storage_organizer",
        system_preamble=STORAGE_ORGANIZER_PREAMBLE,
        capability_mode=CapabilityMode.SANDBOXED_HOST_TOOLS,
        memory_namespace="storage_memory",
        dataset_domain="storage_organizer",
        adapter_domain="storage_organizer",
        allow_web_search=False,
        vision_on_demand=True,
        extra_rules=(
            "Explain every recommendation with concrete evidence and confidence scores. "
            "If evidence is insufficient, report 'unknown' or recommend 'review' instead of deletion."
        ),
    ),
}


def build_system_prompt(profile: AgentProfile, registry: ToolRegistry) -> str:
    """Assemble the complete system prompt for a profile and its permitted tools."""
    parts = [profile.system_preamble.strip()]
    if profile.extra_rules:
        parts.append(profile.extra_rules.strip())

    tool_lines = registry.format_prompt_lines(profile.capability_mode)
    parts.append(tool_lines)
    parts.append("Otherwise respond in plain text.")
    return "\n\n".join(parts)
