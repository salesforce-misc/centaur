"""Run agent turns as nono-sandboxed subprocesses (pattern C).

The orchestration (graph, state, git, credentials) stays in the unsandboxed parent; each agent turn
runs as a fresh ``sandboxed_exec`` child confined by the OS sandbox, reaching the model provider
only through nono's filtering proxy. See ``runner.py`` for the rationale and the parent/child
contract.
"""

from centaur.sandbox.runner import (
    AgentTurn,
    AgentTurnResult,
    AgentTurnRunner,
    SandboxError,
)

__all__ = [
    "AgentTurn",
    "AgentTurnResult",
    "AgentTurnRunner",
    "SandboxError",
]
