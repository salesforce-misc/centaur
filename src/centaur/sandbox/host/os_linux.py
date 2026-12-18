"""The Linux OS providers: a base every distro gets, plus Debian and RHEL refinements.

Exactly one Linux provider matches a host. ``debian`` and ``rhel`` each start from the base and add
what differs (mostly the CA bundle and JDK layout). An unrecognized distro gets the base plus a
preflight warning.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import secrets
import signal
import time
from dataclasses import replace
from pathlib import Path

from centaur.sandbox.host.facts import HostFacts
from centaur.sandbox.host.profile import Contribution, JdkLookup

# What a sandboxed turn needs on any Linux: shared libraries and the linker cache, the system tools,
# name-service files libc reads for user and host lookups, MIME and locale data Python reads at
# import, timezone data, and the alternatives links. Never all of /proc: same-user processes can
# read each other's /proc/<pid>/environ there, which would expose the parent's model key.
_READ_DIRS = (
    "/usr/lib",
    "/usr/lib64",
    "/usr/libexec",
    "/usr/bin",
    "/usr/sbin",
    "/usr/share",
    "/usr/local/bin",
    "/usr/local/lib",
    "/usr/local/share",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc/alternatives",
    "/proc/self",
    "/sys/devices/system/cpu",
)
_READ_FILES = (
    "/etc/ld.so.cache",
    "/etc/mime.types",
    "/etc/passwd",
    "/etc/group",
    "/etc/nsswitch.conf",
    "/etc/hosts",
    "/etc/host.conf",
    "/etc/resolv.conf",
    "/etc/localtime",
    "/etc/os-release",
    "/etc/ssl/openssl.cnf",
    # git's system config: git aborts when one exists but can't be read. System-wide settings
    # (safe.directory, core.autocrlf), not credentials; a credential helper it names runs only if
    # its binary is granted too.
    "/etc/gitconfig",
    "/etc/gitattributes",
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/stat",
)
_RW_FILES = ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/tty")

_DEBIAN_IDS = frozenset({"debian", "ubuntu"})
_RHEL_IDS = frozenset({"rhel", "fedora", "centos", "rocky", "almalinux", "ol"})


def detect(facts: HostFacts) -> bool:
    return facts.platform.startswith("linux")


def distro(facts: HostFacts) -> str:
    """``debian``, ``rhel``, or ``linux`` (unrecognized), from os-release ``ID`` / ``ID_LIKE``."""
    ids = set(facts.os_ids)
    if ids & _DEBIAN_IDS:
        return "debian"
    if ids & _RHEL_IDS:
        return "rhel"
    return "linux"


def _jvm_dir_lookup(facts: HostFacts, patterns: tuple[str, ...]) -> JdkLookup:
    """A JDK lookup over ``/usr/lib/jvm``: the first dir matching a pattern for the release."""

    def lookup(release: int) -> Path | None:
        jvm = facts.path("/usr/lib/jvm")
        if not jvm.is_dir():
            return None
        for pattern in patterns:
            for candidate in sorted(jvm.glob(pattern.format(n=release))):
                if (candidate / "bin" / "java").exists():
                    return candidate.resolve()
        return None

    return lookup


def _arch() -> str:
    machine = os.uname().machine
    return {"x86_64": "amd64", "aarch64": "arm64"}.get(machine, machine)


_PR_SET_CHILD_SUBREAPER = 36
PARENT_TOKEN_ENV = "CENTAUR_PARENT_TOKEN"


class SubreaperProcessReaper:
    """Find and kill turn processes that escaped their process group (``setsid``).

    :meth:`enable` makes the parent a child subreaper (``PR_SET_CHILD_SUBREAPER``), so an orphaned
    descendant is re-parented to it rather than to init, and sets a random per-process
    ``CENTAUR_PARENT_TOKEN`` in ``os.environ`` that every later parent subprocess (git, ssh, gh)
    inherits. Turns never get it: they run with an explicit env.

    :meth:`reap` kills every direct child outside the parent's own process group whose environ
    lacks the token (an unreadable environ counts as no token), and reaps it and any zombie
    child so none accumulate. The parent never detaches its own subprocesses into a new group, so
    its live subprocesses are never selected; detached ones it spawned (``git gc --auto``, an ssh
    ``ControlPersist`` master) carry the token and survive. Called only while no turn is in
    flight, so a running turn (or nono's direct child) is never touched.
    """

    def __init__(self) -> None:
        self._token = ""

    def enable(self) -> None:
        if self._token:
            return
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")
        self._token = os.environ.setdefault(PARENT_TOKEN_ENV, secrets.token_hex(16))

    def reap(self) -> None:
        own_group = os.getpgrp()
        marker = f"\0{PARENT_TOKEN_ENV}={self._token}\0".encode()
        for pid, state, pgrp in _direct_children(os.getpid()):
            if pgrp == own_group:
                continue
            if state != "Z":
                if self._token and marker in _environ(pid):
                    continue  # the parent's own detached helper
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            _wait_reaped(pid)


def _direct_children(parent: int) -> list[tuple[int, str, int]]:
    """``(pid, state, pgrp)`` of each process whose ppid is ``parent``, from ``/proc/*/stat``."""
    found: list[tuple[int, str, int]] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="utf-8") as handle:
                stat = handle.read()
        except OSError:
            continue
        # "pid (comm) state ppid pgrp ..."; comm may hold spaces or parens.
        fields = stat.rsplit(")", 1)[1].split()
        if int(fields[1]) == parent:
            found.append((int(entry), fields[0], int(fields[2])))
    return found


def _environ(pid: int) -> bytes:
    try:
        with open(f"/proc/{pid}/environ", "rb") as handle:
            return b"\0" + handle.read()
    except OSError:
        return b""


def _wait_reaped(pid: int, *, attempts: int = 50, interval: float = 0.02) -> None:
    """Collect ``pid``'s exit status (bounded retry), so no zombie stays behind."""
    for _ in range(attempts):
        try:
            done, _status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return
        if done:
            return
        time.sleep(interval)


_REAPER = SubreaperProcessReaper()


def contribute(facts: HostFacts) -> Contribution:
    """The base every Linux host gets, plus the refinement for its distro."""
    base = Contribution(
        read_dirs=_READ_DIRS,
        read_files=_READ_FILES,
        rw_files=_RW_FILES,
        # A last-resort bundle path several distros provide.
        ca_bundles=("/etc/ssl/cert.pem",),
        jdk_lookups=(_jvm_dir_lookup(facts, ("java-{n}-*", "jdk-{n}*", "java-{n}")),),
        process_reaper=_REAPER,
        userland="gnu",
    )
    kind = distro(facts)
    if kind == "debian":
        return replace(
            base,
            read_dirs=(*base.read_dirs, "/etc/ssl/certs"),
            ca_bundles=("/etc/ssl/certs/ca-certificates.crt", *base.ca_bundles),
            jdk_lookups=(
                _jvm_dir_lookup(facts, (f"java-{{n}}-openjdk-{_arch()}", "java-{n}-openjdk*")),
                *base.jdk_lookups,
            ),
        )
    if kind == "rhel":
        return replace(
            base,
            read_dirs=(*base.read_dirs, "/etc/pki/tls/certs", "/etc/pki/ca-trust/extracted"),
            ca_bundles=(
                "/etc/pki/tls/certs/ca-bundle.crt",
                "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
                *base.ca_bundles,
            ),
            jdk_lookups=(_jvm_dir_lookup(facts, ("java-{n}-openjdk*",)), *base.jdk_lookups),
        )
    name = facts.os_release.get("ID") or "unknown"
    return replace(
        base,
        warnings=(
            f"unrecognized Linux distribution {name!r}: using the generic Linux sandbox profile",
        ),
    )
