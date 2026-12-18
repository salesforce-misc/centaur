"""Package-index redirects for uv/pip, npm/Corepack and Go, and uv's interpreter policy.

The indexes are OPERATOR-CONFIGURED (``[buildenv]`` -> :class:`PackageIndexes`), not hardcoded.
Unset means each tool's PUBLIC default (pypi.org for uv/pip, registry.npmjs.org for npm), so an
out-of-box build resolves from public registries; an operator running an internal mirror sets the
index URLs in ``[buildenv]`` and allows the mirror's host in ``[sandbox.implement].egress_allow``.
Userinfo in an index URL is a credential: the parent turns it into a proxy credential route
(:func:`centaur.sandbox.buildenv.credentials.parse_index_urls`) and the env set here carries only
the URL without it (:func:`strip_userinfo`).
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from centaur.sandbox.buildenv._paths import BuildEnvError
from centaur.sandbox.buildenv.credentials import strip_userinfo

# uv's index env vars (uv >= 0.7). ``UV_DEFAULT_INDEX`` is the primary; ``UV_INDEX`` is a
# space-separated list of ADDITIONAL indexes. uv does not read pip.conf, so these env vars are the
# only way to steer uv (the reason index config is centaur's to set, not left to a staged pip.conf).
_UV_DEFAULT_INDEX_VAR = "UV_DEFAULT_INDEX"
_UV_INDEX_VAR = "UV_INDEX"
# pip's index env vars. Precedence is CLI > env > pip.conf, so when a host pip.conf is staged (which
# may name its own index) we do NOT set ``PIP_INDEX_URL``, leaving the reused config authoritative;
# extras are additive, so ``PIP_EXTRA_INDEX_URL`` is set regardless.
_PIP_INDEX_VAR = "PIP_INDEX_URL"
_PIP_EXTRA_INDEX_VAR = "PIP_EXTRA_INDEX_URL"
# npm's default-registry env var (lowercase, like ``npm_config_cache``). npm has exactly one default
# registry; per-repo/multi-source npm is per-scope (``@scope:registry``) and lives in a staged
# ``.npmrc``, so there is no "extra registries" env. A staged ``.npmrc`` still supplies scope
# mappings; this only replaces the top-level default.
_NPM_REGISTRY_VAR = "npm_config_registry"

# uv's managed Python interpreters (python-build-standalone) download from GitHub releases, a host
# the tight egress does not allow. We do NOT open that egress or fetch an interpreter: like the JDK
# (located on the host via java_home, never downloaded) and git/uv/clang (host-provided, granted
# read-only), the Python interpreter is a host-provided toolchain. ``UV_PYTHON_DOWNLOADS=never``
# tells uv to never reach out: it still uses a system Python (on PATH / the granted host dirs, which
# include the host's uv-managed interpreters, read-only) and fails loudly ("No interpreter found
# ...") for a missing version instead of hanging on a denied github.com. Provision a missing version
# on the host to unblock a run.
_UV_PYTHON_DOWNLOADS_VAR = "UV_PYTHON_DOWNLOADS"
_UV_PYTHON_DOWNLOADS_NEVER = "never"


@dataclass(frozen=True)
class PackageIndexes:
    """Operator-configured package indexes for a build turn (from ``[buildenv]``).

    All optional: ``None``/empty leaves each tool at its public default. ``pypi_index`` is the
    uv/pip primary, ``pypi_extra_indexes`` are additional uv/pip indexes, ``npm_registry`` supplies
    npm and Corepack, and ``go_proxy`` selects a single Go module proxy.
    """

    pypi_index: str | None = None
    pypi_extra_indexes: tuple[str, ...] = ()
    npm_registry: str | None = None
    go_proxy: str | None = field(default=None, repr=False)


def _uv_env(indexes: PackageIndexes) -> dict[str, str]:
    """uv's index + interpreter-download policy, set on a build turn.

    Sets the primary/extra indexes (without userinfo) only when configured (else uv uses its
    default, pypi.org). Always
    sets ``UV_PYTHON_DOWNLOADS=never`` (the host-provided-interpreter rule the JDK also follows).
    """
    env = {_UV_PYTHON_DOWNLOADS_VAR: _UV_PYTHON_DOWNLOADS_NEVER}
    if indexes.pypi_index is not None:
        env[_UV_DEFAULT_INDEX_VAR] = strip_userinfo(indexes.pypi_index)
    if indexes.pypi_extra_indexes:
        env[_UV_INDEX_VAR] = " ".join(map(strip_userinfo, indexes.pypi_extra_indexes))
    return env


def _npm_registry_env(indexes: PackageIndexes) -> dict[str, str]:
    """Use the same registry for npm packages and Corepack's package manager downloads.

    Unset leaves npm at registry.npmjs.org. A staged host ``.npmrc`` still supplies scope mappings;
    this only replaces the top-level default registry.
    """
    if indexes.npm_registry is None:
        return {}
    registry = strip_userinfo(indexes.npm_registry)
    # Corepack appends "/<package>" to its base URL, including the slash.
    return {_NPM_REGISTRY_VAR: registry, "COREPACK_NPM_REGISTRY": registry.rstrip("/")}


def _go_proxy_url(url: str) -> str:
    """Return a single credential-free proxy URL without any Go fallback directives."""
    # Go splits on either delimiter. Treating a list as one URL could expose the credentials
    # of a later proxy in the first URL's path.
    if "," in url or "|" in url:
        raise BuildEnvError("Set [buildenv].go_proxy to a single Go module proxy URL")
    proxy = strip_userinfo(url)
    parts = urlsplit(proxy)
    if parts.scheme == "file" and (parts.netloc or not parts.path.startswith("/")):
        raise BuildEnvError("A Go file proxy requires an absolute file:/// path")
    return proxy


def _go_proxy_env(indexes: PackageIndexes) -> dict[str, str]:
    """Leave Go's defaults alone unless a single module proxy is configured."""
    if indexes.go_proxy is None:
        return {}
    return {"GOPROXY": _go_proxy_url(indexes.go_proxy)}


def _pip_index_env(indexes: PackageIndexes, staged_ecosystems: Set[str]) -> dict[str, str]:
    """pip's index env for a build turn.

    ``PIP_INDEX_URL`` is set from ``pypi_index`` ONLY when no host pip.conf was staged (a reused
    pip.conf may name its own index, and env would override it). ``PIP_EXTRA_INDEX_URL`` is
    additive, so it is set from ``pypi_extra_indexes`` regardless of a staged pip.conf. Nothing
    configured => pip uses its default (pypi.org). URL userinfo is never carried.
    """
    env: dict[str, str] = {}
    if indexes.pypi_index is not None and "pip" not in staged_ecosystems:
        env[_PIP_INDEX_VAR] = strip_userinfo(indexes.pypi_index)
    if indexes.pypi_extra_indexes:
        env[_PIP_EXTRA_INDEX_VAR] = " ".join(map(strip_userinfo, indexes.pypi_extra_indexes))
    return env
