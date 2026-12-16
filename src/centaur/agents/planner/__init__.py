"""The planning agent: runs inside the nono sandbox, grounds the plan, returns it.

The agent runs entirely inside a sandboxed child (see ``centaur.sandbox``); network is confined by
the OS sandbox to the model backend host(s). It grounds the plan in a read-only checkout of the
target repo (harness ``FileSystem``/``RepoContext`` over a ``LocalWorkspace``), plus any optional
read-only context-repo clones through the ``context_*`` tools (``centaur.agents.planner.agent``).
"""

from centaur.agents.planner.agent import (
    build_planner,
)

__all__ = [
    "build_planner",
]
