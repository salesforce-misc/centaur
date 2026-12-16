"""Unit tests for ``centaur.sandbox.buildenv.caches``: the ``__deps__`` root + cache redirects."""

from __future__ import annotations

from pathlib import Path

from centaur.sandbox.buildenv import caches

CACHE_VARS: tuple[tuple[str, str], ...] = (
    ("UV_CACHE_DIR", "uv"),
    ("UV_PYTHON_INSTALL_DIR", "uv-python"),
    ("PIP_CACHE_DIR", "pip"),
    ("npm_config_cache", "npm"),
    ("YARN_GLOBAL_FOLDER", "yarn"),
    ("GRADLE_USER_HOME", "gradle"),
    ("CARGO_HOME", "cargo"),
    ("GOMODCACHE", "go/mod"),
    ("GOPATH", "go/path"),
)


def test_deps_env_is_the_nine_cache_redirects_in_order() -> None:
    assert caches._DEPS_ENV == CACHE_VARS


def test_ensure_deps_root_creates_the_dir_and_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "state" / "__deps__"
    assert caches.ensure_deps_root(target) == target
    assert target.is_dir()
    (target / "keep").write_text("x")
    assert caches.ensure_deps_root(target) == target
    assert (target / "keep").read_text() == "x"  # never wiped


def test_cache_env_maps_every_var_under_deps_root_then_goflags(deps_root: Path) -> None:
    env = caches._cache_env(deps_root)
    assert list(env.items()) == [
        *((var, str(deps_root / sub)) for var, sub in CACHE_VARS),
        ("GOFLAGS", "-modcacherw"),
    ]
