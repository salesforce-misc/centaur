"""The Linux OS providers: a base every distro gets, plus Debian and RHEL refinements.

Exactly one Linux provider matches a host. ``debian`` and ``rhel`` each start from the base and add
what differs (mostly the CA bundle and JDK layout). An unrecognized distro gets the base plus a
preflight warning.
"""

from __future__ import annotations

import os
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


def contribute(facts: HostFacts) -> Contribution:
    """The base every Linux host gets, plus the refinement for its distro."""
    base = Contribution(
        read_dirs=_READ_DIRS,
        read_files=_READ_FILES,
        rw_files=_RW_FILES,
        # A last-resort bundle path several distros provide.
        ca_bundles=("/etc/ssl/cert.pem",),
        jdk_lookups=(_jvm_dir_lookup(facts, ("java-{n}-*", "jdk-{n}*", "java-{n}")),),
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
