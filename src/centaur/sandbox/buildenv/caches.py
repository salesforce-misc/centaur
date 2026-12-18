"""The per-repo dependency cache root (``__deps__/<repo_key>``) and the cache env into it."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from centaur.sandbox.buildenv._paths import BuildEnvError

# Ecosystem cache redirects: (env var, subdir under the repo's deps root). ALWAYS exported when a
# turn has a deps_root (an unused var costs nothing when the tool is absent). The single source of
# truth.
_DEPS_ENV: tuple[tuple[str, str], ...] = (
    ("UV_CACHE_DIR", "uv"),
    ("PIP_CACHE_DIR", "pip"),
    ("npm_config_cache", "npm"),
    ("COREPACK_HOME", "corepack"),
    ("YARN_GLOBAL_FOLDER", "yarn"),
    ("GRADLE_USER_HOME", "gradle"),
    ("CARGO_HOME", "cargo"),
    ("GOCACHE", "go/build"),
    # Go >= 1.21 stores downloaded toolchains in the module cache, so this moves them too.
    ("GOMODCACHE", "go/mod"),
    ("GOPATH", "go/path"),
)


def ensure_deps_root(deps_dir: Path, repo_key: str) -> Path:
    """Create and return ``deps_dir/<repo_key>``, the repo's own cache root (never deleted).

    Same-repo tasks share it; turns are granted only this subdir, never ``deps_dir`` itself.
    Raises :class:`BuildEnvError` when ``repo_key`` is not one safe path segment, or when the entry
    already exists as a symlink, a non-directory or a directory owned by another uid (``deps_dir``
    was turn-writable in earlier versions, so a planted entry is possible).
    """
    if not repo_key or repo_key in (".", "..") or "/" in repo_key or os.sep in repo_key:
        raise BuildEnvError(f"repo key is not a single path segment: {repo_key!r}")
    deps_dir.mkdir(parents=True, exist_ok=True)
    root = deps_dir / repo_key
    try:
        root.mkdir(mode=0o700)
    except FileExistsError:
        pass
    st = root.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise BuildEnvError(
            f"refusing dependency cache {root}: not a directory owned by this user (a symlink or "
            "planted entry); remove it by hand"
        )
    return root


def _cache_env(deps_root: Path) -> dict[str, str]:
    """Every ``_DEPS_ENV`` cache var under ``deps_root`` (tuple order), then ``GOFLAGS``."""
    env = {var: str(deps_root / sub) for var, sub in _DEPS_ENV}
    env["GOFLAGS"] = "-modcacherw"
    return env
