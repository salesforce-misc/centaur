"""``HostFacts``: the inputs host providers read, as one injectable snapshot.

Providers never touch ``sys.platform``, the filesystem or ``subprocess`` directly: they read a
``HostFacts``. The real one (:func:`real_host_facts`) is built once in the unsandboxed parent; tests
build one from a fake filesystem and fake commands, so every provider is testable on any OS.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

# A command runner: argv -> stripped stdout, or None when the command is missing, fails or times
# out. Providers use it for host probes such as ``xcode-select -p`` or ``java_home -v 17``.
CommandRunner = Callable[[tuple[str, ...]], str | None]


def _run_command(argv: tuple[str, ...]) -> str | None:
    try:
        out = subprocess.run(list(argv), capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def parse_os_release(text: str) -> dict[str, str]:
    """``/etc/os-release`` as a dict: ``KEY=value`` lines, quotes stripped, comments skipped."""
    fields: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        fields[key.strip()] = value
    return fields


@dataclass(frozen=True)
class HostFacts:
    """What providers may know about the host.

    * ``platform``: ``sys.platform`` (``darwin``, ``linux``).
    * ``os_release``: the parsed ``/etc/os-release`` (empty off Linux or when absent).
    * ``home``: the operator's home directory.
    * ``env``: the parent's environment (providers read named variables, e.g. ``NVM_DIR``).
    * ``root``: the filesystem root host paths are resolved under. ``/`` for the real host; a temp
      dir in tests, so a provider's ``facts.path("/etc/mime.types")`` lands in the fake tree.
    * ``run``: runs a host probe command (see :data:`CommandRunner`).
    * ``which``: ``shutil.which`` against the parent's PATH.
    """

    platform: str
    os_release: Mapping[str, str] = field(default_factory=dict)
    home: Path = field(default_factory=Path.home)
    env: Mapping[str, str] = field(default_factory=dict)
    root: Path = Path("/")
    run: CommandRunner = _run_command
    which: Callable[[str], str | None] = shutil.which

    def path(self, host_path: str | Path) -> Path:
        """A host path as a real path: under :attr:`root` for a string, as-is for a ``Path``.

        Providers name OS locations as strings (``"/etc/mime.types"``), which map under
        :attr:`root`; paths they derive from facts (``home``, a probe's answer, a prefix) are
        already real ``Path`` objects and pass through unchanged.
        """
        if isinstance(host_path, Path) or self.root == Path("/"):
            return Path(host_path)
        return self.root / host_path.lstrip("/")

    def resolve(self, host_path: str | Path) -> Path | None:
        """The real path of ``host_path`` (symlinks followed), or ``None`` when it is absent."""
        try:
            return self.path(host_path).resolve(strict=True)
        except OSError:
            return None

    @property
    def os_ids(self) -> tuple[str, ...]:
        """``ID`` then each ``ID_LIKE`` entry from os-release, lower-cased (``()`` when absent)."""
        ids = [self.os_release.get("ID", "")]
        ids += self.os_release.get("ID_LIKE", "").split()
        return tuple(i.lower() for i in ids if i)


def real_host_facts() -> HostFacts:
    """The facts of the host this process runs on."""
    release: dict[str, str] = {}
    if sys.platform.startswith("linux"):
        for candidate in ("/etc/os-release", "/usr/lib/os-release"):
            try:
                release = parse_os_release(Path(candidate).read_text(encoding="utf-8"))
                break
            except OSError:
                continue
    return HostFacts(platform=sys.platform, os_release=release, env=dict(os.environ))
