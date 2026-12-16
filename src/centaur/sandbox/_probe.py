"""Tiny child entrypoint for sandbox confinement tests: ``python -m centaur.sandbox._probe``.

Reads a job from ``$CENTAUR_TURN_INPUT`` describing paths to read/write (and an optional loopback
connect), performs each probe, and writes the booleans to ``$CENTAUR_TURN_RESULT``. Lives inside the
package (not tests/) so the sandboxed child can import it via the runner's PYTHONPATH.

The ``connect`` probe models the parent-managed-service pattern: the parent (unsandboxed) holds a
loopback listener (e.g. a docker-published Postgres on ``127.0.0.1:5432``), and the sandboxed child
reaches it ONLY when its port is allow-listed via the sandbox policy's ``loopback_ports`` (otherwise
``proxy_only`` blocks the socket). It is the one probe that touches the network, and only localhost.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path


def main() -> int:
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


if __name__ == "__main__":
    raise SystemExit(main())
