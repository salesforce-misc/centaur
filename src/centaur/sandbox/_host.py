"""Host facts both the sandbox runner and the build env need: the CA bundle and ``DEVELOPER_DIR``.

Resolved in the unsandboxed parent. Kept in a neutral module (importing nothing from
``centaur.sandbox``) so :mod:`centaur.sandbox.runner` (which grants them as read roots) and
:mod:`centaur.sandbox.buildenv` (which exports them in the shell env and builds the JDK truststore
from the bundle) can share them without importing each other.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Default active developer dir when ``xcode-select -p`` can't be consulted. The Command Line Tools
# live here; a full-Xcode host overrides via xcode-select (we read the real value in the parent).
_DEFAULT_DEVELOPER_DIR = "/Library/Developer/CommandLineTools"


def _developer_dir() -> Path | None:
    """The active Xcode/CLT developer dir, resolved in the parent, for the child ``DEVELOPER_DIR``.

    Many ``/usr/bin`` tools (``make``, ``otool``, ``clang``, ``cc``, ``ld``, ``xcrun``, …) are the
    *same* Apple ``libxcselect`` shim: each resolves the active developer dir, then re-execs the
    real tool under it. Inside the sandbox that resolution fails and the shim pops the "install
    command line developer tools" GUI dialog (the same failure the git-on-PATH fix dodged, but git
    was homebrew — these tools have no non-shim copy on PATH). The shim consults ``$DEVELOPER_DIR``
    first, so exporting a valid one short-circuits the probe entirely — covering every shim tool at
    once, not just git. Resolved here (unsandboxed) via ``xcode-select -p`` so it is correct for
    both CLT-only and full-Xcode hosts; falls back to the CLT default path. Returns the dir only
    when it exists, so it is granted/exported best-effort.
    """
    candidates: list[str] = []
    env_dir = os.environ.get("DEVELOPER_DIR")
    if env_dir:
        candidates.append(env_dir)
    try:
        out = subprocess.run(
            ["/usr/bin/xcode-select", "-p"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            candidates.append(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass  # best-effort; fall through to the default
    candidates.append(_DEFAULT_DEVELOPER_DIR)
    for candidate in candidates:
        try:
            resolved = Path(candidate).resolve(strict=True)
        except OSError:
            continue
        if resolved.is_dir():
            return resolved
    return None


def _developer_dir_env() -> dict[str, str]:
    """``{"DEVELOPER_DIR": <dir>}`` for the child env, or ``{}`` when no developer dir is found."""
    dev_dir = _developer_dir()
    return {"DEVELOPER_DIR": str(dev_dir)} if dev_dir is not None else {}


def _system_ca_bundle() -> Path | None:
    """The resolved system CA bundle so the child's TLS to the model provider verifies."""
    try:
        return Path("/etc/ssl/cert.pem").resolve(strict=True)
    except OSError:
        return None


def _ca_bundle_env() -> dict[str, str]:
    """``SSL_CERT_FILE``/``REQUESTS_CA_BUNDLE`` pointing at the RESOLVED system CA bundle.

    Set on the child so every TLS client it (or its shell subprocesses) runs verifies against the
    system roots the proxy tunnels to, rather than a tool's bundled default. Points at the resolved
    target (for example a corporate CA bundle elsewhere on disk), not the ``/etc/ssl/cert.pem``
    symlink, because only the target is a granted read root (the symlink path itself is denied).
    Empty when no bundle resolves (the grant step already handles absence). ``REQUESTS_CA_BUNDLE``
    covers ``requests``/``pip``, which do not read ``SSL_CERT_FILE``.
    """
    ca = _system_ca_bundle()
    if ca is None:
        return {}
    return {"SSL_CERT_FILE": str(ca), "REQUESTS_CA_BUNDLE": str(ca)}
