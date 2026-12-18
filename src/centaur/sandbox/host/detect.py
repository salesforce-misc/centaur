"""``detect_host``: pick the OS provider, run the matching toolchain providers, merge."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, replace

from centaur.sandbox.host import os_linux, os_macos, toolchains
from centaur.sandbox.host.facts import HostFacts, real_host_facts
from centaur.sandbox.host.profile import Contribution, HostProfile, merge


@dataclass(frozen=True)
class Provider:
    """A named ``detect`` / ``contribute`` pair."""

    name: str
    detect: Callable[[HostFacts], bool]
    contribute: Callable[[HostFacts], Contribution]


# Toolchain providers, in PATH-precedence order: an earlier provider's bin dirs come first. Version
# managers go before Homebrew, matching a shell where the operator's chosen version (nvm's default
# Node, rustup's toolchain) wins over a Homebrew-installed copy of the same tool.
TOOLCHAIN_PROVIDERS: tuple[Provider, ...] = (
    Provider("node-managers", toolchains.node_managers_detect, toolchains.node_managers_contribute),
    Provider("rustup", toolchains.rustup_detect, toolchains.rustup_contribute),
    Provider("homebrew", toolchains.homebrew_detect, toolchains.homebrew_contribute),
    Provider("go", toolchains.go_detect, toolchains.go_contribute),
    Provider("uv-python", toolchains.uv_python_detect, toolchains.uv_python_contribute),
)


def _os_provider(facts: HostFacts) -> tuple[str, Contribution]:
    if os_macos.detect(facts):
        return os_macos.NAME, os_macos.contribute(facts)
    if os_linux.detect(facts):
        return os_linux.distro(facts), os_linux.contribute(facts)
    return "unsupported", Contribution(
        warnings=(f"unsupported host platform {facts.platform!r}: no host sandbox profile",)
    )


def detect_host(facts: HostFacts) -> HostProfile:
    """The :class:`HostProfile` for ``facts``: exactly one OS provider, then every toolchain match.

    A toolchain provider that raises is skipped with a warning, never fatal: a broken install of
    one tool must not stop every turn.
    """
    os_name, os_contribution = _os_provider(facts)
    contributions: list[tuple[str, Contribution]] = [(os_name, os_contribution)]
    warnings: list[str] = []
    for provider in TOOLCHAIN_PROVIDERS:
        try:
            if provider.detect(facts):
                contributions.append((provider.name, provider.contribute(facts)))
        except Exception as exc:  # noqa: BLE001 - one broken toolchain must not break the host
            warnings.append(f"{provider.name}: skipped ({type(exc).__name__}: {exc})")
    profile = merge(os_name, facts, contributions)
    return replace(profile, warnings=(*profile.warnings, *warnings)) if warnings else profile


@functools.cache
def host_profile() -> HostProfile:
    """The profile of the host this process runs on, detected once per process."""
    return detect_host(real_host_facts())
