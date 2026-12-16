"""Path guards shared by the build-env modules (leaf module: imports no other build-env code)."""

from __future__ import annotations

from pathlib import Path


class BuildEnvError(RuntimeError):
    """A build-env path cannot be expressed safely (e.g. a space in a launcher-split arg)."""


def _require_spacefree(path: Path, what: str) -> str:
    """Return ``str(path)`` or raise if it contains whitespace.

    ``MAVEN_ARGS`` (Maven's launcher) and ``JAVA_TOOL_OPTIONS`` (the JVM) are split on whitespace by
    their launchers with NO quoting mechanism: shell quoting does not apply, so a path with a space
    truncates there (Maven: settings file not found; JVM: unrecognized option). Several injected
    args embed a path we cannot move out of those strings (``-s <settings>``,
    ``-Djavax.net.ssl.trustStore=<p12>``, ``-Dmaven.repo.local=<repo>``). So we GUARANTEE the path
    is space-free rather than try to quote it; if it is not, fail loudly naming the offender rather
    than silently truncating. The paths are centaur-owned (state dir / scratch), so this only trips
    on a state/scratch dir chosen with a space in it, which the operator can fix.
    """
    text = str(path)
    if any(ch.isspace() for ch in text):
        raise BuildEnvError(
            f"{what} path contains whitespace and cannot be passed through MAVEN_ARGS/"
            f"JAVA_TOOL_OPTIONS (neither honors quoting): {text!r}. Use a state dir without spaces."
        )
    return text
