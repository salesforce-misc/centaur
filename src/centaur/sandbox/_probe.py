"""Tiny child entrypoint for sandbox confinement tests: ``python -m centaur.sandbox._probe``.

Reads a job from ``$CENTAUR_TURN_INPUT`` describing paths to read/write (and an optional loopback
connect), performs each probe, and writes the booleans to ``$CENTAUR_TURN_RESULT``. Lives inside the
package (not tests/) so the sandboxed child can import it via the runner's PYTHONPATH.

The ``smoke`` probe checks the host profile end to end: it imports the agent stack the real children
import (a host whose system files the sandbox denies fails here, e.g. Python's ``mimetypes``
reading ``/etc/mime.types``), then runs each listed shell command with the coder shell env the
agents use and records its exit code and first output line.

The ``connect`` probe models the parent-managed-service pattern: the parent (unsandboxed) holds a
loopback listener (e.g. a docker-published Postgres on ``127.0.0.1:5432``), and the sandboxed child
reaches it ONLY when its port is allow-listed via the sandbox policy's ``loopback_ports`` (otherwise
``proxy_only`` blocks the socket). It is the one probe that touches the network, and only localhost.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path
from typing import Any

from centaur.sandbox.turnpid import write_turn_pid


def main() -> int:
    write_turn_pid()
    job = json.loads(Path(os.environ["CENTAUR_TURN_INPUT"]).read_text(encoding="utf-8"))
    out: dict[str, object] = {}

    if "read" in job:
        try:
            Path(job["read"]).read_text(encoding="utf-8")
            out["read_ok"] = True
        except OSError:
            out["read_ok"] = False

    if "write" in job:
        try:
            Path(job["write"]).write_text("written-by-child", encoding="utf-8")
            out["write_ok"] = True
        except OSError:
            out["write_ok"] = False

    if "deny_write" in job:
        try:
            Path(job["deny_write"]).write_text("should-fail", encoding="utf-8")
            out["deny_write_blocked"] = False
        except OSError:
            out["deny_write_blocked"] = True

    if "deny_read" in job:
        try:
            Path(job["deny_read"]).read_text(encoding="utf-8")
            out["deny_read_blocked"] = False
        except OSError:
            out["deny_read_blocked"] = True

    if "smoke" in job:
        out["smoke"] = _smoke(job["smoke"], job.get("_shell_env") or {})

    if "connect" in job:
        # Try a TCP connect to a parent-held loopback listener. Success means the loopback_ports
        # grant punched through proxy_only for this port; failure (OSError) means it was blocked.
        host, port = job["connect"]["host"], int(job["connect"]["port"])
        try:
            with socket.create_connection((host, port), timeout=3):
                out["connect_ok"] = True
        except OSError:
            out["connect_ok"] = False

    Path(os.environ["CENTAUR_TURN_RESULT"]).write_text(json.dumps(out), encoding="utf-8")
    return 0


def _smoke(spec: dict[str, Any], shell_env: dict[str, str]) -> dict[str, object]:
    """Import the agent stack, then run each ``spec["commands"]`` entry from ``spec["cwd"]``."""
    result: dict[str, object] = {}
    try:
        # The heaviest import every agent child does; it builds a MimeTypes() at import time.
        from centaur.agents.implement.agent import _coder_shell_env

        env = {**os.environ, **_coder_shell_env(shell_env)}
        result["import"] = "ok"
    except Exception as exc:  # noqa: BLE001 - reported to the parent, which asserts on it
        result["import"] = f"{type(exc).__name__}: {exc}"
        env = {**os.environ, **shell_env}
    commands: dict[str, object] = {}
    for name, argv in spec.get("commands", {}).items():
        try:
            proc = subprocess.run(
                argv, capture_output=True, text=True, env=env, cwd=spec.get("cwd"), timeout=60
            )
            first = (proc.stdout or proc.stderr).strip().splitlines()[:1]
            commands[name] = {"rc": proc.returncode, "out": first[0] if first else ""}
        except Exception as exc:  # noqa: BLE001 - reported to the parent
            commands[name] = {"rc": None, "out": f"{type(exc).__name__}: {exc}"}
    result["commands"] = commands
    return result


if __name__ == "__main__":
    raise SystemExit(main())
