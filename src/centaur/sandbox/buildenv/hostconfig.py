"""Host build config (npm/pip): locating it, ecosystem gating and credential-free staging."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from centaur.sandbox.buildenv.credentials import CredentialRoute, parse_npmrc, parse_pip_conf

logger = logging.getLogger(__name__)

# Host config reused when present: (ecosystem, override env var, defaults under $HOME, scratch
# file name). The override var also points the sandbox at the staged scratch copy. Maven is staged
# separately (merged with the nono proxies, see _stage_maven_settings); it has no override var.
#
# The defaults mirror each tool's real user-config search on this platform (parent and sandbox run
# the same OS, so matching the host's pip/npm discovery is what makes the staged copy correct). We
# do NOT key on XDG_CONFIG_HOME: pip does not honour it on macOS (its user config stays at
# ``~/.config/pip/pip.conf`` regardless), so the stable, documented knob is the override var.
_HOST_CONFIGS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("npm", "NPM_CONFIG_USERCONFIG", (".npmrc",), "npmrc"),
    (
        "pip",
        "PIP_CONFIG_FILE",
        (
            ".config/pip/pip.conf",
            "Library/Application Support/pip/pip.conf",
            ".pip/pip.conf",
        ),
        "pip.conf",
    ),
)

# Root markers that put a worktree in an ecosystem: the single gating table for credential routes,
# per-turn config staging and preflight. Glob patterns, matched in the worktree root only.
_ECOSYSTEM_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("npm", ("package.json",)),
    ("pip", ("pyproject.toml", "requirements*.txt", "setup.py", "setup.cfg", "uv.lock")),
    ("maven", ("pom.xml",)),
)

# Host config parsers: (routes, credential-free text) per ecosystem.
HOST_CONFIG_PARSERS: dict[str, Callable[[str], tuple[tuple[CredentialRoute, ...], str]]] = {
    "npm": parse_npmrc,
    "pip": parse_pip_conf,
}


def worktree_ecosystems(worktree: Path) -> frozenset[str]:
    """The ecosystems whose root marker (``_ECOSYSTEM_MARKERS``) is a file in ``worktree``."""
    return frozenset(
        eco
        for eco, patterns in _ECOSYSTEM_MARKERS
        if any(p.is_file() for pattern in patterns for p in worktree.glob(pattern))
    )


def locate_host_config(
    override_var: str | None,
    default_rels: Sequence[str],
    *,
    env: Mapping[str, str] = os.environ,
) -> Path | None:
    """Locate a host build-config file in the PARENT's env (which has the real ``$HOME``).

    An override naming the null device disables discovery. Otherwise prefer an existing override
    file, then the first existing ``$HOME/<rel>`` of ``default_rels``. Missing configs are skipped.
    """
    if override_var:
        override = env.get(override_var)
        if override == os.devnull:
            return None
        if override and Path(override).is_file():
            return Path(override)
    home = env.get("HOME")
    if not home:
        return None
    for rel in default_rels:
        candidate = Path(home) / rel
        if candidate.is_file():
            return candidate
    return None


def _write_private(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` created mode 0600."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.chmod(path, 0o600)


def _stage_host_configs(
    scratch: Path, host_configs: Sequence[tuple[str, Path]]
) -> tuple[tuple[str, Path], ...]:
    """Write each located host config (npm/pip) into scratch (0600) without its credentials.

    The staged text comes from :data:`HOST_CONFIG_PARSERS`: auth lines and URL userinfo are
    dropped (those credentials are proxy routes), registry, scope and index settings are kept.
    Best-effort: an unknown ecosystem or unreadable file is skipped (nothing staged, no env var).
    """
    names = {eco: name for eco, _var, _defaults, name in _HOST_CONFIGS}
    staged: list[tuple[str, Path]] = []
    for eco, source in host_configs:
        if eco not in names:
            continue
        target = scratch / names[eco]
        try:
            _routes, clean = HOST_CONFIG_PARSERS[eco](source.read_text())
            _write_private(target, clean.encode())
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("could not stage host %s config %s: %s", eco, source, exc)
            continue
        staged.append((eco, target))
    return tuple(staged)


def _host_config_env(
    staged_configs: Sequence[tuple[str, Path]],
) -> tuple[dict[str, str], set[str]]:
    """The override var of each staged config (staged order) and the set of staged ecosystems.

    Each override var (``NPM_CONFIG_USERCONFIG``/``PIP_CONFIG_FILE``) points at its scratch copy. An
    ecosystem without an override var adds no env var but still counts as staged.
    """
    override_vars = {eco: var for eco, var, _defaults, _name in _HOST_CONFIGS}
    env: dict[str, str] = {}
    staged_ecosystems: set[str] = set()
    for eco, path in staged_configs:
        staged_ecosystems.add(eco)
        if eco in override_vars:
            env[override_vars[eco]] = str(path)
    return env, staged_ecosystems
