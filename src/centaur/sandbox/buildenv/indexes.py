"""Package-index redirects for uv/pip/npm, and uv's interpreter policy.

The indexes are OPERATOR-CONFIGURED (``[buildenv]`` -> :class:`PackageIndexes`), not hardcoded.
Unset means each tool's PUBLIC default (pypi.org for uv/pip, registry.npmjs.org for npm), so an
out-of-box build resolves from public registries; an operator running an internal mirror sets the
index URLs in ``[buildenv]`` and allows the mirror's host in ``[sandbox.implement].egress_allow``.
Index URLs are not credentials: auth to a private index comes from the staged host config
(``pip.conf`` / ``.npmrc``), never from here.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass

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
# ``.npmrc``, so there is no "extra registries" env. A staged ``.npmrc`` still supplies ``_auth``
# and scope mappings; this only replaces the top-level default.
_NPM_REGISTRY_VAR = "npm_config_registry"

# uv's managed Python interpreters (python-build-standalone) download from GitHub releases, a host
# the tight egress does not allow. We do NOT open that egress or fetch an interpreter: like the JDK
# (located on the host via java_home, never downloaded) and git/uv/clang (host-provided, granted
# read-only), the Python interpreter is a host-provided toolchain. ``UV_PYTHON_DOWNLOADS=never``
# tells uv to never reach out: it still uses a system Python (on PATH / the granted host dirs) or
# one already in the shared managed cache (``UV_PYTHON_INSTALL_DIR`` -> ``__deps__/uv-python``,
# granted read-write across runs), and fails loudly ("No interpreter found ...") for a version in
# neither, instead of hanging on a denied github.com. Provision a missing version on the host (or
# pre-warm the cache) to unblock a run.
_UV_PYTHON_DOWNLOADS_VAR = "UV_PYTHON_DOWNLOADS"
_UV_PYTHON_DOWNLOADS_NEVER = "never"


@dataclass(frozen=True)
class PackageIndexes:
    """Operator-configured package indexes for a build turn (from ``[buildenv]``).

    All optional: ``None``/empty leaves each tool at its public default. ``pypi_index`` is the
    uv/pip primary; ``pypi_extra_indexes`` are additional uv/pip indexes; ``npm_registry`` is npm's
    single default registry.
    """

    pypi_index: str | None = None
    pypi_extra_indexes: tuple[str, ...] = ()
    npm_registry: str | None = None


def _uv_env(indexes: PackageIndexes) -> dict[str, str]:
    """uv's index + interpreter-download policy, set on a build turn.

    Sets the primary/extra indexes only when configured (else uv uses its default, pypi.org). Always
    sets ``UV_PYTHON_DOWNLOADS=never`` (the host-provided-interpreter rule the JDK also follows).
    """
    env = {_UV_PYTHON_DOWNLOADS_VAR: _UV_PYTHON_DOWNLOADS_NEVER}
    if indexes.pypi_index is not None:
        env[_UV_DEFAULT_INDEX_VAR] = indexes.pypi_index
    if indexes.pypi_extra_indexes:
        env[_UV_INDEX_VAR] = " ".join(indexes.pypi_extra_indexes)
    return env


def _npm_registry_env(indexes: PackageIndexes) -> dict[str, str]:
    """``{npm_config_registry: <configured>}`` when a registry is configured, else ``{}``.

    Unset leaves npm at registry.npmjs.org. A staged host ``.npmrc`` still supplies ``_auth`` and
    scope mappings; this only replaces the top-level default registry.
    """
    if indexes.npm_registry is None:
        return {}
    return {_NPM_REGISTRY_VAR: indexes.npm_registry}


def _pip_index_env(indexes: PackageIndexes, staged_ecosystems: Set[str]) -> dict[str, str]:
    """pip's index env for a build turn.

    ``PIP_INDEX_URL`` is set from ``pypi_index`` ONLY when no host pip.conf was staged (a reused
    pip.conf may name its own index, and env would override it). ``PIP_EXTRA_INDEX_URL`` is
    additive, so it is set from ``pypi_extra_indexes`` regardless of a staged pip.conf. Nothing
    configured => pip uses its default (pypi.org).
    """
    env: dict[str, str] = {}
    if indexes.pypi_index is not None and "pip" not in staged_ecosystems:
        env[_PIP_INDEX_VAR] = indexes.pypi_index
    if indexes.pypi_extra_indexes:
        env[_PIP_EXTRA_INDEX_VAR] = " ".join(indexes.pypi_extra_indexes)
    return env
