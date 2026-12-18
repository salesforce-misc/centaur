"""Host support: what a sandboxed turn needs from this machine, detected once in the parent.

Every OS- or package-manager-specific fact lives here and nowhere else. One OS provider matches
(``macos``, or ``linux`` with a ``debian`` or ``rhel`` refinement); then any number of toolchain
providers (Homebrew, Node version managers, rustup, uv-managed Python). Each contributes host paths
and settings; :func:`detect_host` merges them into one :class:`HostProfile` that the runner (grants,
PATH, env) and the build env (CA bundle, JDK) read.

Rules for providers:

* Grant the narrowest real paths. ``merge`` resolves symlinks and drops paths that don't exist.
* Never all of ``/proc`` (same-user ``/proc/<pid>/environ`` would expose the parent's model key),
  never ``$HOME`` or ``/tmp``, and never a package manager's mutable data (Homebrew's ``var``).
* Detect from host facts only. Nothing an agent produced decides a grant.

Imports nothing from :mod:`centaur.sandbox` outside this package, so the runner and the build env
can both depend on it.
"""

from __future__ import annotations

from centaur.sandbox.host.detect import TOOLCHAIN_PROVIDERS, Provider, detect_host, host_profile
from centaur.sandbox.host.facts import HostFacts, parse_os_release, real_host_facts
from centaur.sandbox.host.profile import (
    Contribution,
    HostProfile,
    JdkLookup,
    ProcessReaper,
    Userland,
    merge,
)

__all__ = [
    "TOOLCHAIN_PROVIDERS",
    "Contribution",
    "HostFacts",
    "HostProfile",
    "JdkLookup",
    "ProcessReaper",
    "Provider",
    "Userland",
    "detect_host",
    "host_profile",
    "merge",
    "parse_os_release",
    "real_host_facts",
]
