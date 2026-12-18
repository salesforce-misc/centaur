"""The turn entrypoint's pid handoff: ``$CENTAUR_TURN_PID`` (stdlib only).

A turn's entrypoint calls :func:`write_turn_pid` before anything else runs, so the parent learns
the turn's process-group leader and kills the group once the turn returns. The parent trusts only
the first value it reads (see :mod:`centaur.sandbox.runner`). Dependency-free so the light
sandbox probe can import it as well as the agent children.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def write_turn_pid() -> None:
    """Write ``os.getpid()`` to ``$CENTAUR_TURN_PID`` atomically (temp file + ``os.replace``).

    A no-op when the variable is unset (a child run outside the runner).
    """
    target = os.environ.get("CENTAUR_TURN_PID")
    if not target:
        return
    path = Path(target)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
