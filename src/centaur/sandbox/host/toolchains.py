"""Toolchain providers for tools installed outside the OS layout.

Zero or more match a host. Each grants its install tree read-only (never a mutable data dir) and
puts its bin dir on the child PATH. Writes such as caches and registries go to ``__deps__`` through
the build env, never to these trees. Providers detect from host facts only, never from anything an
agent produced.

apt, dnf and the npm/pip that ship with the OS need no provider: their tools live under ``/usr``,
which the OS provider covers.
"""

from __future__ import annotations

from pathlib import Path

from centaur.sandbox.host.facts import HostFacts
from centaur.sandbox.host.profile import Contribution, JdkLookup

# --- Homebrew (macOS Apple Silicon and Intel, Linuxbrew) --------------------------------------

_BREW_PREFIXES = ("/opt/homebrew", "/usr/local", "/home/linuxbrew/.linuxbrew")
# The read-only parts of a prefix tools run from. Never ``var`` (service data such as a Homebrew
# Postgres cluster) or the rest of ``etc``; ``etc/ca-certificates`` holds the CA bundle Homebrew's
# own OpenSSL and curl read.
_BREW_TREES = (
    "bin",
    "sbin",
    "opt",
    "Cellar",
    "lib",
    "libexec",
    "share",
    "include",
    "Frameworks",
    "etc/ca-certificates",
    "etc/openssl@3",
)


# Single config files Homebrew tools read at startup and abort without: git's system config
# (Homebrew's git uses <prefix>/etc/gitconfig as its "system" file) and gitattributes.
_BREW_FILES = ("etc/gitconfig", "etc/gitattributes")


def _brew_prefix(facts: HostFacts) -> Path | None:
    """The Homebrew prefix: the first one holding a ``bin/brew`` (``/usr/local`` only with one)."""
    for prefix in _BREW_PREFIXES:
        if (facts.path(prefix) / "bin" / "brew").exists():
            return facts.path(prefix)
    return None


def _brew_jdk_lookup(facts: HostFacts, prefix: Path) -> JdkLookup:
    def lookup(release: int) -> Path | None:
        opt = prefix / "opt" / f"openjdk@{release}"
        for home in (opt / "libexec" / "openjdk.jdk" / "Contents" / "Home", opt):
            if (home / "bin" / "java").exists():
                return home.resolve()
        return None

    return lookup


def homebrew_detect(facts: HostFacts) -> bool:
    return _brew_prefix(facts) is not None


def homebrew_contribute(facts: HostFacts) -> Contribution:
    prefix = _brew_prefix(facts)
    assert prefix is not None
    return Contribution(
        read_dirs=tuple(prefix / tree for tree in _BREW_TREES),
        read_files=tuple(prefix / f for f in _BREW_FILES),
        path_tools=(prefix / "bin", prefix / "sbin"),
        jdk_lookups=(_brew_jdk_lookup(facts, prefix),),
    )


# --- Official Go distribution -----------------------------------------------------------------

_GO_ROOT = "/usr/local/go"


def go_detect(facts: HostFacts) -> bool:
    """Require a standalone Go install with the driver, standard library and compiler."""
    root = facts.path(_GO_ROOT)
    return (
        not root.is_symlink()
        and (root / "bin/go").is_file()
        and (root / "src/runtime").is_dir()
        and any(c.is_file() for c in (root / "pkg/tool").glob("*/compile"))
    )


def go_contribute(facts: HostFacts) -> Contribution:
    """Grant the official Go tree read-only and let the selected binary locate its own GOROOT.

    A global GOROOT would pair a higher-priority Homebrew Go with the wrong standard library.
    """
    root = facts.path(_GO_ROOT)
    return Contribution(read_dirs=(root,), path_tools=(root / "bin",))


# --- uv-managed Python interpreters -----------------------------------------------------------


def _uv_python_dir(facts: HostFacts) -> Path | None:
    """Where uv keeps its managed interpreters on the host (``uv python dir``)."""
    explicit = facts.env.get("UV_PYTHON_INSTALL_DIR")
    if explicit:
        return Path(explicit)
    data = facts.env.get("XDG_DATA_HOME")
    base = Path(data) if data else facts.home / ".local" / "share"
    return base / "uv" / "python"


def uv_python_detect(facts: HostFacts) -> bool:
    found = _uv_python_dir(facts)
    return found is not None and found.is_dir()


def uv_python_contribute(facts: HostFacts) -> Contribution:
    """Grant the host's uv-managed interpreters read-only and put each one's bin on the PATH.

    Turns cannot write here, and the build env sets ``UV_PYTHON_DOWNLOADS=never``. With their bin
    dirs on the PATH (after the system ``/usr/bin``), ``uv venv`` and ``uv sync`` find them as
    ordinary interpreters and never need a download.
    """
    root = _uv_python_dir(facts)
    assert root is not None
    interpreters = sorted((d for d in root.iterdir() if (d / "bin").is_dir()), reverse=True)
    return Contribution(
        read_dirs=(root,),
        path_after_system=tuple(d / "bin" for d in interpreters),
    )


# --- Node version managers (nvm, fnm, Volta) --------------------------------------------------


def _node_manager_dirs(facts: HostFacts) -> list[Path]:
    dirs: list[Path] = []
    nvm = facts.env.get("NVM_DIR")
    for candidate in (Path(nvm) if nvm else None, facts.home / ".nvm"):
        if candidate is not None and (candidate / "versions" / "node").is_dir():
            dirs.append(candidate)
            break
    fnm = facts.env.get("FNM_DIR")
    for candidate in (
        Path(fnm) if fnm else None,
        facts.home / ".local" / "share" / "fnm",
        facts.home / "Library" / "Application Support" / "fnm",
    ):
        if candidate is not None and (candidate / "node-versions").is_dir():
            dirs.append(candidate)
            break
    volta = facts.env.get("VOLTA_HOME")
    for candidate in (Path(volta) if volta else None, facts.home / ".volta"):
        if candidate is not None and (candidate / "bin").is_dir():
            dirs.append(candidate)
            break
    return dirs


def _nvm_default_bin(nvm: Path) -> Path | None:
    """The bin dir of nvm's default Node: ``alias/default`` (a version or a major), else newest."""
    versions = nvm / "versions" / "node"
    installed = sorted(
        (v for v in versions.iterdir() if (v / "bin" / "node").exists()),
        key=lambda v: [int(p) if p.isdigit() else 0 for p in v.name.lstrip("v").split(".")],
        reverse=True,
    )
    try:
        wanted = (nvm / "alias" / "default").read_text(encoding="utf-8").strip().lstrip("v")
    except OSError:
        wanted = ""
    for version in installed:
        name = version.name.lstrip("v")
        if wanted and (name == wanted or name.startswith(wanted + ".")):
            return version / "bin"
    return installed[0] / "bin" if installed else None


def node_managers_detect(facts: HostFacts) -> bool:
    return bool(_node_manager_dirs(facts))


def node_managers_contribute(facts: HostFacts) -> Contribution:
    """Grant each manager's install tree read-only and put its default Node on the PATH.

    nvm's default version is put on the PATH directly (nvm itself is a shell function, so it does
    not run in the sandbox). fnm and Volta expose their active Node through a bin of shims.
    """
    read: list[Path] = []
    path: list[Path] = []
    for root in _node_manager_dirs(facts):
        read.append(root)
        if (root / "versions" / "node").is_dir():
            default = _nvm_default_bin(root)
            if default is not None:
                path.append(default)
        elif (root / "bin").is_dir():
            path.append(root / "bin")
        elif (root / "aliases" / "default" / "bin").is_dir():
            path.append(root / "aliases" / "default" / "bin")
    return Contribution(read_dirs=tuple(read), path_tools=tuple(path))


# --- rustup -----------------------------------------------------------------------------------


def _rustup_dirs(facts: HostFacts) -> tuple[Path, Path]:
    cargo = facts.env.get("CARGO_HOME")
    rustup = facts.env.get("RUSTUP_HOME")
    return (
        Path(cargo) if cargo else facts.home / ".cargo",
        Path(rustup) if rustup else facts.home / ".rustup",
    )


def rustup_detect(facts: HostFacts) -> bool:
    cargo, rustup = _rustup_dirs(facts)
    return (cargo / "bin" / "rustup").exists() and (rustup / "toolchains").is_dir()


def rustup_contribute(facts: HostFacts) -> Contribution:
    """Grant the rustup proxies and toolchains read-only; ``~/.cargo/bin`` goes on the PATH.

    Only ``~/.cargo/bin`` is granted, not all of ``~/.cargo``: the build env points ``CARGO_HOME``
    at ``__deps__``, so registry and git caches never touch the host's. The rustup proxies read
    ``RUSTUP_HOME`` for the toolchains, so the build env must keep it pointing at the host's
    (read-only) rustup home: that is set here.
    """
    cargo, rustup = _rustup_dirs(facts)
    return Contribution(
        read_dirs=(cargo / "bin", rustup / "toolchains", rustup / "update-hashes"),
        read_files=(rustup / "settings.toml",),
        path_tools=(cargo / "bin",),
        env={"RUSTUP_HOME": str(rustup)},
    )
