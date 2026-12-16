"""The persistent ``__deps__`` root and the per-ecosystem cache env redirects into it."""

from __future__ import annotations

from pathlib import Path

# Ecosystem cache redirects: (env var, subdir under __deps__). ALWAYS exported when a turn has a
# deps_root — an unused var costs nothing when the tool is absent. The single source of truth.
_DEPS_ENV: tuple[tuple[str, str], ...] = (
    ("UV_CACHE_DIR", "uv"),
    ("UV_PYTHON_INSTALL_DIR", "uv-python"),
    ("PIP_CACHE_DIR", "pip"),
    ("npm_config_cache", "npm"),
    ("YARN_GLOBAL_FOLDER", "yarn"),
    ("GRADLE_USER_HOME", "gradle"),
    ("CARGO_HOME", "cargo"),
    # Go >= 1.21 stores downloaded toolchains in the module cache, so this moves them too.
    ("GOMODCACHE", "go/mod"),
    ("GOPATH", "go/path"),
)


def ensure_deps_root(deps_dir: Path) -> Path:
    """Create the persistent ``__deps__`` root (``exist_ok``; centaur never deletes it)."""
    deps_dir.mkdir(parents=True, exist_ok=True)
    return deps_dir


def _cache_env(deps_root: Path) -> dict[str, str]:
    """Every ``_DEPS_ENV`` cache var under ``deps_root`` (tuple order), then ``GOFLAGS``."""
    env = {var: str(deps_root / sub) for var, sub in _DEPS_ENV}
    env["GOFLAGS"] = "-modcacherw"
    return env
