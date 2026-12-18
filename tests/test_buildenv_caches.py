"""Unit tests for ``centaur.sandbox.buildenv.caches``: the per-repo deps root + cache redirects."""

from __future__ import annotations

from pathlib import Path

import pytest

from centaur.sandbox.buildenv import BuildEnvError, caches

CACHE_VARS: tuple[tuple[str, str], ...] = (
    ("UV_CACHE_DIR", "uv"),
    ("PIP_CACHE_DIR", "pip"),
    ("npm_config_cache", "npm"),
    ("COREPACK_HOME", "corepack"),
    ("YARN_GLOBAL_FOLDER", "yarn"),
    ("GRADLE_USER_HOME", "gradle"),
    ("CARGO_HOME", "cargo"),
    ("GOCACHE", "go/build"),
    ("GOMODCACHE", "go/mod"),
    ("GOPATH", "go/path"),
)


def test_deps_env_is_the_cache_redirects_in_order() -> None:
    assert caches._DEPS_ENV == CACHE_VARS


def test_ensure_deps_root_creates_the_repo_dir_and_is_idempotent(tmp_path: Path) -> None:
    deps = tmp_path / "state" / "__deps__"
    target = deps / "acme__foo"
    assert caches.ensure_deps_root(deps, "acme__foo") == target
    assert target.is_dir()
    (target / "keep").write_text("x")
    assert caches.ensure_deps_root(deps, "acme__foo") == target
    assert (target / "keep").read_text() == "x"  # never wiped


def test_ensure_deps_root_gives_each_repo_its_own_root(tmp_path: Path) -> None:
    deps = tmp_path / "__deps__"
    a = caches.ensure_deps_root(deps, "acme__a")
    b = caches.ensure_deps_root(deps, "acme__b")
    assert a != b
    assert a.parent == deps and b.parent == deps


def test_ensure_deps_root_refuses_a_symlinked_repo_dir(tmp_path: Path) -> None:
    deps = tmp_path / "__deps__"
    deps.mkdir()
    other = tmp_path / "other-repo-cache"
    other.mkdir()
    # An earlier turn could write __deps__ itself, so it may have planted this.
    (deps / "acme__foo").symlink_to(other, target_is_directory=True)
    with pytest.raises(BuildEnvError):
        caches.ensure_deps_root(deps, "acme__foo")


@pytest.mark.parametrize("key", ["", ".", "..", "a/b", "../x"])
def test_ensure_deps_root_refuses_a_key_that_is_not_one_path_segment(
    tmp_path: Path, key: str
) -> None:
    with pytest.raises(BuildEnvError):
        caches.ensure_deps_root(tmp_path / "__deps__", key)


def test_cache_env_maps_every_var_under_deps_root_then_goflags(deps_root: Path) -> None:
    env = caches._cache_env(deps_root)
    assert list(env.items()) == [
        *((var, str(deps_root / sub)) for var, sub in CACHE_VARS),
        ("GOFLAGS", "-modcacherw"),
    ]
