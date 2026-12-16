"""Test-only structural fingerprint of a built pydantic-ai ``Agent``.

Used to pin that an agent built through the shared ``AgentParams`` packing is equivalent to the one
the per-builder signatures produced: the same name, tool retries, model settings (incl. reasoning
effort), output type, and the same ordered capability stack with the same budget/loop knobs.
Path-valued fields (``working_dir``) are deliberately excluded so the fingerprint is tmp-path free.
"""

from __future__ import annotations

from typing import Any

# Capability attributes that carry a model/budget/loop/output-cap parameter worth pinning.
_KNOBS = (
    "window",
    "repeated_call_threshold",
    "repeated_result_threshold",
    "max_iterations",
    "warning_threshold",
    "critical_remaining_iterations",
    "soft_request_limit",
    "max_tokens",
    "context_window",
    "read_only",
    "over_tokens",
)


def fingerprint(agent: Any) -> dict[str, Any]:
    """The comparable structure of ``agent`` (see module docstring)."""
    caps: list[tuple[str, dict[str, Any]]] = []
    for cap in agent.root_capability.capabilities:
        knobs = {k: getattr(cap, k) for k in _KNOBS if k in getattr(cap, "__dict__", {})}
        caps.append((type(cap).__name__, knobs))
    output = agent._output_type
    return {
        "name": agent.name,
        "tool_retries": agent._max_tool_retries,
        "model_settings": dict(agent.model_settings or {}),
        "output_type": getattr(getattr(output, "outputs", output), "__name__", repr(output)),
        "capabilities": caps,
    }
