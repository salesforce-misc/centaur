"""``Contribution`` (what one provider adds) and ``HostProfile`` (the merged result).

A provider returns a :class:`Contribution` of host paths and settings. :func:`merge` folds the
contributions, in provider order, into one :class:`HostProfile`, keeping only paths that exist and
resolving every one (a granted symlink would not let the child follow it to its target). The profile
is the single object the runner and the build env read, so host knowledge has one home.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from centaur.sandbox.host.facts import HostFacts

Userland = Literal["bsd", "gnu"]

# A JDK lookup strategy: a Java feature release (17, 21, ...) -> a JDK home, or None. Strategies are
# tried in contribution order; the first hit wins.
JdkLookup = Callable[[int], Path | None]


class ProcessReaper(Protocol):
    """OS hook that finds and kills turn processes that escaped the turn's process group.

    * ``enable()``: called once per parent process, before any turn runs.
    * ``reap()``: kill (and reap) escaped turn processes; called only while no turn is in flight.
    """

    def enable(self) -> None: ...

    def reap(self) -> None: ...


@dataclass(frozen=True)
class Contribution:
    """What one provider adds. Every field is optional; paths need not exist (merge filters them).

    * ``read_dirs`` / ``read_files``: granted read-only, as their resolved targets (nono
      canonicalizes every grant, so the child reaches a symlink through its target's grant).
    * ``rw_files``: device files granted read-write (``/dev/null``, ...).
    * ``path_tools``: child PATH dirs of toolchain-installed tools, first after the venv.
    * ``path_before_system``: child PATH dirs placed after the tool dirs and before ``/usr/bin``
      (macOS's developer ``usr/bin``, which must lose to a Homebrew git but beat Apple's shims).
    * ``path_after_system``: child PATH dirs after the system ones (fallback interpreters).
    * ``env``: child env vars every shell command needs (e.g. ``DEVELOPER_DIR``).
    * ``ca_bundles``: candidate system CA bundle paths, in preference order (first existing wins).
    * ``jdk_lookups``: JDK lookup strategies.
    * ``process_reaper``: the OS hook for turn processes that escaped their group, if any.
    * ``userland``: whether the system tools are BSD or GNU flavoured.
    * ``warnings``: shown by preflight.
    """

    read_dirs: Sequence[str | Path] = ()
    read_files: Sequence[str | Path] = ()
    rw_files: Sequence[str | Path] = ()
    path_tools: Sequence[str | Path] = ()
    path_before_system: Sequence[str | Path] = ()
    path_after_system: Sequence[str | Path] = ()
    env: dict[str, str] = field(default_factory=dict)
    ca_bundles: Sequence[str | Path] = ()
    jdk_lookups: Sequence[JdkLookup] = ()
    process_reaper: ProcessReaper | None = None
    userland: Userland | None = None
    warnings: Sequence[str] = ()


@dataclass(frozen=True)
class HostProfile:
    """The host's sandbox-relevant facts, resolved once in the parent.

    * ``os_name``: the OS provider that matched (``macos``, ``debian``, ``rhel``, ``linux``, or
      ``unsupported``).
    * ``providers``: every provider that contributed, OS first, in order.
    * ``read_dirs`` / ``read_files`` / ``rw_files``: resolved, existing, deduplicated grants.
    * ``path_tools`` / ``path_before_system`` / ``path_after_system``: existing child PATH dirs,
      in the order :meth:`child_path` lays them out.
    * ``env``: child env vars for every shell command.
    * ``ca_bundle``: the resolved system CA bundle, or ``None``.
    * ``userland``: ``bsd`` or ``gnu``.
    * ``warnings``: preflight warnings (e.g. an unrecognized Linux distro).
    * ``process_reaper``: the OS hook for escaped turn processes, or ``None`` (macOS has none).
    """

    os_name: str
    providers: tuple[str, ...] = ()
    read_dirs: tuple[Path, ...] = ()
    read_files: tuple[Path, ...] = ()
    rw_files: tuple[Path, ...] = ()
    path_tools: tuple[Path, ...] = ()
    path_before_system: tuple[Path, ...] = ()
    path_after_system: tuple[Path, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    ca_bundle: Path | None = None
    userland: Userland = "gnu"
    warnings: tuple[str, ...] = ()
    jdk_lookups: tuple[JdkLookup, ...] = field(default=(), repr=False, compare=False)
    process_reaper: ProcessReaper | None = field(default=None, repr=False, compare=False)

    def child_path(self, first: Sequence[Path] = (), extra_tools: Sequence[Path] = ()) -> str:
        """The child PATH: ``first``, tool dirs, pre-system dirs, ``/usr/bin``, ``/bin``, fallbacks.

        ``first`` is the venv's bin; ``extra_tools`` are dirs of tools found on the parent's PATH
        (git, uv) that no provider placed. Each dir appears once, at its earliest position.
        """
        seen: dict[str, None] = {}
        for entry in (
            *first,
            *self.path_tools,
            *extra_tools,
            *self.path_before_system,
            Path("/usr/bin"),
            Path("/bin"),
            *self.path_after_system,
        ):
            seen.setdefault(str(entry), None)
        return os.pathsep.join(seen)

    def find_jdk(self, release: int | None) -> Path | None:
        """The host JDK home for ``release``: the first lookup that returns an existing dir."""
        if release is None:
            return None
        for lookup in self.jdk_lookups:
            try:
                found = lookup(release)
            except Exception:  # noqa: BLE001 - a JDK probe is best-effort; try the next one
                continue
            if found is not None and found.is_dir():
                return found
        return None


def _add(seen: dict[Path, None], path: Path) -> None:
    seen.setdefault(path, None)


def _grant(facts: HostFacts, raw: str | Path, *, want_dir: bool) -> Path | None:
    """``raw`` resolved (symlinks followed), or ``None`` when absent or the wrong kind."""
    target = facts.resolve(raw)
    if target is None or target.is_dir() != want_dir:
        return None
    return target


def merge(
    os_name: str, facts: HostFacts, contributions: Sequence[tuple[str, Contribution]]
) -> HostProfile:
    """Fold provider contributions into a :class:`HostProfile` (existing, resolved paths only)."""
    read_dirs: dict[Path, None] = {}
    read_files: dict[Path, None] = {}
    rw_files: dict[Path, None] = {}
    tools: dict[Path, None] = {}
    before: dict[Path, None] = {}
    after: dict[Path, None] = {}
    env: dict[str, str] = {}
    ca_candidates: list[str | Path] = []
    lookups: list[JdkLookup] = []
    reaper: ProcessReaper | None = None
    userland: Userland = "gnu"
    warnings: list[str] = []
    for _name, c in contributions:
        for raw in c.read_dirs:
            if (d := _grant(facts, raw, want_dir=True)) is not None:
                _add(read_dirs, d)
        for raw in c.read_files:
            if (f := _grant(facts, raw, want_dir=False)) is not None:
                _add(read_files, f)
        for raw in c.rw_files:
            if (r := facts.resolve(raw)) is not None and not r.is_dir():
                _add(rw_files, r)
        for raw in c.path_tools:
            if facts.path(raw).is_dir():
                _add(tools, facts.path(raw))
        for raw in c.path_before_system:
            if facts.path(raw).is_dir():
                _add(before, facts.path(raw))
        for raw in c.path_after_system:
            if facts.path(raw).is_dir():
                _add(after, facts.path(raw))
        env.update(c.env)
        ca_candidates += list(c.ca_bundles)
        lookups += list(c.jdk_lookups)
        if c.process_reaper is not None:
            reaper = c.process_reaper
        if c.userland is not None:
            userland = c.userland
        warnings += list(c.warnings)
    ca_bundle = next(
        (r for r in (facts.resolve(c) for c in ca_candidates) if r and r.is_file()), None
    )
    return HostProfile(
        os_name=os_name,
        providers=tuple(name for name, _ in contributions),
        read_dirs=tuple(read_dirs),
        read_files=tuple(read_files),
        rw_files=tuple(rw_files),
        path_tools=tuple(tools),
        path_before_system=tuple(before),
        path_after_system=tuple(after),
        env=env,
        ca_bundle=ca_bundle,
        userland=userland,
        warnings=tuple(warnings),
        jdk_lookups=tuple(lookups),
        process_reaper=reaper,
    )
