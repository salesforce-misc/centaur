"""Unit tests for ``centaur.sandbox.buildenv.indexes``: configurable PyPI/npm indexes + uv policy.

Indexes are operator-configured (``[buildenv]`` -> ``PackageIndexes``), defaulting to each tool's
public registry; an internal mirror is opt-in. uv ignores pip.conf, so its index env is the only way
to steer it; pip's primary is suppressed when a host pip.conf is staged; npm has a single registry.
"""

from __future__ import annotations

from centaur.sandbox.buildenv import indexes
from centaur.sandbox.buildenv.indexes import PackageIndexes

MIRROR_PYPI = "https://mirror.example.com/pypi/simple"
MIRROR_PYPI_EXTRA = "https://other.example.com/pypi/simple"
MIRROR_NPM = "https://mirror.example.com/npm/"


def test_uv_env_default_only_sets_never_download() -> None:
    # Nothing configured: uv uses its public default index, but interpreters are still host-provided
    # (never fetched from github.com, a denied host).
    assert indexes._uv_env(PackageIndexes()) == {"UV_PYTHON_DOWNLOADS": "never"}


def test_uv_env_sets_primary_and_extra_indexes_when_configured() -> None:
    env = indexes._uv_env(
        PackageIndexes(pypi_index=MIRROR_PYPI, pypi_extra_indexes=(MIRROR_PYPI_EXTRA,))
    )
    assert env == {
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_DEFAULT_INDEX": MIRROR_PYPI,
        "UV_INDEX": MIRROR_PYPI_EXTRA,
    }


def test_pip_index_env_default_is_empty() -> None:
    # Nothing configured => pip uses its public default; centaur sets no index env.
    assert indexes._pip_index_env(PackageIndexes(), set()) == {}


def test_pip_index_env_sets_primary_without_a_staged_pip_conf() -> None:
    idx = PackageIndexes(pypi_index=MIRROR_PYPI)
    assert indexes._pip_index_env(idx, set()) == {"PIP_INDEX_URL": MIRROR_PYPI}
    assert indexes._pip_index_env(idx, {"npm"}) == {"PIP_INDEX_URL": MIRROR_PYPI}


def test_pip_index_env_omits_primary_when_pip_was_staged() -> None:
    # A reused host pip.conf owns pip's primary index (env would override config); extras are still
    # additive and so are set regardless.
    idx = PackageIndexes(pypi_index=MIRROR_PYPI, pypi_extra_indexes=(MIRROR_PYPI_EXTRA,))
    assert indexes._pip_index_env(idx, {"pip"}) == {"PIP_EXTRA_INDEX_URL": MIRROR_PYPI_EXTRA}
    assert indexes._pip_index_env(idx, {"npm", "pip"}) == {"PIP_EXTRA_INDEX_URL": MIRROR_PYPI_EXTRA}


def test_npm_registry_env_default_is_empty() -> None:
    # Nothing configured => npm uses registry.npmjs.org; centaur sets no registry env.
    assert indexes._npm_registry_env(PackageIndexes()) == {}


def test_npm_registry_env_sets_the_single_registry_when_configured() -> None:
    assert indexes._npm_registry_env(PackageIndexes(npm_registry=MIRROR_NPM)) == {
        "npm_config_registry": MIRROR_NPM
    }
