"""Unit tests for ``centaur.sandbox.host``: host detection and providers over a fake filesystem.

Every test builds a ``HostFacts`` whose ``root`` is a temp dir, so a provider asking for
``/etc/mime.types`` sees the fake tree, never the machine running the tests. Commands
(``xcode-select``, ``java_home``) are fakes too. Pure: no nono, no network.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

from centaur.sandbox.host import (
    Contribution,
    HostFacts,
    HostProfile,
    detect_host,
    merge,
    parse_os_release,
)
from centaur.sandbox.host.os_linux import distro


def _tree(root: Path, dirs: Iterable[str] = (), files: Iterable[str] = ()) -> None:
    for d in dirs:
        (root / d.lstrip("/")).mkdir(parents=True, exist_ok=True)
    for f in files:
        path = root / f.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n")


def _facts(
    root: Path,
    platform: str,
    *,
    os_release: Mapping[str, str] | None = None,
    env: Mapping[str, str] | None = None,
    commands: Mapping[tuple[str, ...], str] | None = None,
) -> HostFacts:
    home = root / "home" / "dev"
    home.mkdir(parents=True, exist_ok=True)
    table = dict(commands or {})
    return HostFacts(
        platform=platform,
        os_release=dict(os_release or {}),
        home=home,
        env=dict(env or {}),
        root=root,
        run=lambda argv: table.get(tuple(argv)),
        which=lambda _name: None,
    )


def _host(p: Path, root: Path) -> str:
    """``p`` as the host path it stands for (``<root>/etc/x`` -> ``/etc/x``)."""
    return "/" + str(p.relative_to(root.resolve()))


def _granted(profile: HostProfile, root: Path) -> set[str]:
    paths = (*profile.read_dirs, *profile.read_files, *profile.rw_files)
    return {_host(p, root) for p in paths}


_LINUX_DIRS = (
    "/usr/lib",
    "/usr/bin",
    "/usr/share",
    "/usr/local/bin",
    "/etc/alternatives",
    "/proc/self",
    "/sys/devices/system/cpu",
)
_LINUX_FILES = (
    "/etc/ld.so.cache",
    "/etc/mime.types",
    "/etc/passwd",
    "/etc/group",
    "/etc/resolv.conf",
    "/etc/gitconfig",
    "/proc/cpuinfo",
    "/dev/null",
    "/dev/urandom",
)

# --- os-release and distro ---------------------------------------------------------------------


def test_parse_os_release_strips_quotes_and_skips_comments() -> None:
    text = "# comment\nID=\"ubuntu\"\nID_LIKE=debian\nVERSION_ID='24.04'\n\nbogus line\n"
    assert parse_os_release(text) == {"ID": "ubuntu", "ID_LIKE": "debian", "VERSION_ID": "24.04"}


@pytest.mark.parametrize(
    ("release", "expected"),
    [
        ({"ID": "debian"}, "debian"),
        ({"ID": "ubuntu", "ID_LIKE": "debian"}, "debian"),
        ({"ID": "pop", "ID_LIKE": "ubuntu debian"}, "debian"),
        ({"ID": "rhel", "ID_LIKE": "fedora"}, "rhel"),
        ({"ID": "rocky", "ID_LIKE": "rhel centos fedora"}, "rhel"),
        ({"ID": "fedora"}, "rhel"),
        ({"ID": "arch"}, "linux"),
        ({}, "linux"),
    ],
)
def test_distro_from_id_and_id_like(tmp_path: Path, release: dict[str, str], expected: str) -> None:
    assert distro(_facts(tmp_path, "linux", os_release=release)) == expected


# --- Linux -------------------------------------------------------------------------------------


def test_debian_grants_the_files_python_and_libc_read(tmp_path: Path) -> None:
    # /etc/mime.types is what crashed a sandboxed turn on Ubuntu: pydantic-ai builds a MimeTypes()
    # at import, which reads it when it exists.
    _tree(
        tmp_path,
        dirs=(*_LINUX_DIRS, "/etc/ssl/certs"),
        files=(*_LINUX_FILES, "/etc/ssl/certs/ca-certificates.crt"),
    )
    facts = _facts(tmp_path, "linux", os_release={"ID": "ubuntu", "ID_LIKE": "debian"})
    profile = detect_host(facts)

    assert profile.os_name == "debian"
    assert profile.userland == "gnu"
    granted = _granted(profile, tmp_path)
    for path in (*_LINUX_DIRS, *_LINUX_FILES):
        assert path in granted, path
    assert profile.ca_bundle == (tmp_path / "etc/ssl/certs/ca-certificates.crt").resolve()
    assert _host(profile.rw_files[0], tmp_path) == "/dev/null"
    assert profile.warnings == ()


def test_rhel_uses_the_pki_bundle(tmp_path: Path) -> None:
    bundle = "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem"
    _tree(tmp_path, dirs=("/etc/pki/tls/certs",), files=(bundle,))
    # RHEL's ca-bundle.crt is a symlink into ca-trust/extracted: the profile holds the target.
    (tmp_path / "etc/pki/tls/certs/ca-bundle.crt").symlink_to(tmp_path / bundle.lstrip("/"))
    facts = _facts(tmp_path, "linux", os_release={"ID": "rocky", "ID_LIKE": "rhel centos fedora"})
    profile = detect_host(facts)
    assert profile.os_name == "rhel"
    assert profile.ca_bundle == (tmp_path / bundle.lstrip("/")).resolve()


def test_unknown_distro_gets_the_base_profile_and_a_warning(tmp_path: Path) -> None:
    _tree(tmp_path, dirs=_LINUX_DIRS, files=_LINUX_FILES)
    profile = detect_host(_facts(tmp_path, "linux", os_release={"ID": "arch"}))
    assert profile.os_name == "linux"
    assert "/etc/mime.types" in _granted(profile, tmp_path)
    assert len(profile.warnings) == 1 and "'arch'" in profile.warnings[0]


def test_linux_never_grants_all_of_proc_home_or_tmp(tmp_path: Path) -> None:
    # Same-user processes can read each other's /proc/<pid>/environ, which would expose the
    # parent's model key; HOME and /tmp hold other runs' and the operator's files.
    _tree(tmp_path, dirs=(*_LINUX_DIRS, "/proc/1", "/tmp"), files=_LINUX_FILES)
    profile = detect_host(_facts(tmp_path, "linux", os_release={"ID": "debian"}))
    granted = _granted(profile, tmp_path)
    assert "/proc" not in granted
    assert "/proc/1" not in granted
    assert "/tmp" not in granted
    assert not any(g == "/home/dev" or g.startswith("/home/dev/") for g in granted)


def test_symlinked_grant_resolves_to_its_target(tmp_path: Path) -> None:
    # /etc/localtime is a symlink into /usr/share/zoneinfo: the grant is the real file, since nono
    # canonicalizes every path and the child reaches the link through its target.
    _tree(tmp_path, files=("/usr/share/zoneinfo/Etc/UTC",))
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc/localtime").symlink_to(tmp_path / "usr/share/zoneinfo/Etc/UTC")
    profile = detect_host(_facts(tmp_path, "linux", os_release={"ID": "debian"}))
    assert (tmp_path / "usr/share/zoneinfo/Etc/UTC").resolve() in profile.read_files


def test_debian_jdk_lookup_finds_the_versioned_jvm_dir(tmp_path: Path) -> None:
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(os.uname().machine, os.uname().machine)
    _tree(tmp_path, files=(f"/usr/lib/jvm/java-21-openjdk-{arch}/bin/java",))
    profile = detect_host(_facts(tmp_path, "linux", os_release={"ID": "debian"}))
    assert profile.find_jdk(21) == (tmp_path / f"usr/lib/jvm/java-21-openjdk-{arch}").resolve()
    assert profile.find_jdk(17) is None
    assert profile.find_jdk(None) is None


# --- macOS -------------------------------------------------------------------------------------


def test_macos_profile_has_the_developer_dir_and_bsd_userland(tmp_path: Path) -> None:
    dev = tmp_path / "Library/Developer/CommandLineTools"
    _tree(tmp_path, dirs=("/usr/lib", "/System", str(dev.relative_to(tmp_path)) + "/usr/bin"))
    profile = detect_host(_facts(tmp_path, "darwin"))
    assert profile.os_name == "macos"
    assert profile.userland == "bsd"
    # DEVELOPER_DIR short-circuits the /usr/bin libxcselect shims, so make/clang don't pop the CLT
    # dialog in the sandbox; its usr/bin goes before /usr/bin on the child PATH.
    assert profile.env == {"DEVELOPER_DIR": str(dev.resolve())}
    assert profile.path_before_system == (dev / "usr" / "bin",)
    assert "/System" in _granted(profile, tmp_path)


def test_macos_developer_dir_prefers_env_then_xcode_select(tmp_path: Path) -> None:
    xcode = tmp_path / "Applications/Xcode.app/Contents/Developer"
    clt = tmp_path / "Library/Developer/CommandLineTools"
    xcode.mkdir(parents=True)
    clt.mkdir(parents=True)
    from_select = _facts(tmp_path, "darwin", commands={("/usr/bin/xcode-select", "-p"): str(xcode)})
    assert detect_host(from_select).env["DEVELOPER_DIR"] == str(xcode.resolve())
    from_env = _facts(tmp_path, "darwin", env={"DEVELOPER_DIR": str(clt)})
    assert detect_host(from_env).env["DEVELOPER_DIR"] == str(clt.resolve())


def test_macos_without_a_developer_dir_sets_no_env(tmp_path: Path) -> None:
    profile = detect_host(_facts(tmp_path, "darwin"))
    assert profile.env == {}
    assert profile.path_before_system == ()


def test_macos_ca_bundle_is_the_resolved_etc_ssl_target(tmp_path: Path) -> None:
    _tree(tmp_path, files=("/opt/corp-pki/bundle.pem",))
    (tmp_path / "etc/ssl").mkdir(parents=True)
    (tmp_path / "etc/ssl/cert.pem").symlink_to(tmp_path / "opt/corp-pki/bundle.pem")
    profile = detect_host(_facts(tmp_path, "darwin"))
    assert profile.ca_bundle == (tmp_path / "opt/corp-pki/bundle.pem").resolve()


def test_macos_jdk_lookup_asks_java_home(tmp_path: Path) -> None:
    jdk = tmp_path / "jdk-17.jdk/Contents/Home"
    jdk.mkdir(parents=True)
    facts = _facts(tmp_path, "darwin", commands={("/usr/libexec/java_home", "-v", "17"): str(jdk)})
    profile = detect_host(facts)
    assert profile.find_jdk(17) == jdk
    assert profile.find_jdk(21) is None


def test_unsupported_platform_reports_a_warning(tmp_path: Path) -> None:
    profile = detect_host(_facts(tmp_path, "win32"))
    assert profile.os_name == "unsupported"
    assert profile.warnings


# --- Homebrew ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("platform", "prefix"),
    [
        ("darwin", "/opt/homebrew"),
        ("darwin", "/usr/local"),
        ("linux", "/home/linuxbrew/.linuxbrew"),
    ],
)
def test_homebrew_grants_tool_trees_but_never_var(
    tmp_path: Path, platform: str, prefix: str
) -> None:
    trees = ("bin/brew", "Cellar/git/2.50/bin/git", "opt/README", "var/postgresql/PG_VERSION")
    _tree(
        tmp_path, files=[f"{prefix}/{t}" for t in trees] + [f"{prefix}/etc/ca-certificates/c.pem"]
    )
    profile = detect_host(_facts(tmp_path, platform, os_release={"ID": "debian"}))
    assert "homebrew" in profile.providers
    granted = _granted(profile, tmp_path)
    assert f"{prefix}/bin" in granted
    assert f"{prefix}/Cellar" in granted
    assert f"{prefix}/etc/ca-certificates" in granted
    # var holds service data (e.g. a Homebrew Postgres cluster): never granted.
    assert not any(g == f"{prefix}/var" or g.startswith(f"{prefix}/var/") for g in granted)
    assert f"{prefix}/etc" not in granted
    # Homebrew's bin comes before /usr/bin, so a Homebrew git beats Apple's stub.
    assert profile.path_tools[0] == tmp_path / prefix.lstrip("/") / "bin"


def test_usr_local_without_brew_is_not_homebrew(tmp_path: Path) -> None:
    _tree(tmp_path, dirs=("/usr/local/bin",))
    profile = detect_host(_facts(tmp_path, "darwin"))
    assert "homebrew" not in profile.providers


def test_homebrew_jdk_lookup(tmp_path: Path) -> None:
    home = "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"
    _tree(tmp_path, files=("/opt/homebrew/bin/brew", f"{home}/bin/java"))
    profile = detect_host(_facts(tmp_path, "darwin"))
    assert profile.find_jdk(21) == (tmp_path / home.lstrip("/")).resolve()


# --- Official Go distribution ------------------------------------------------------------------


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_go_grants_only_the_official_install_and_exposes_its_bin(
    tmp_path: Path, platform: str
) -> None:
    facts = _facts(tmp_path, platform, os_release={"ID": "debian"})
    root = facts.path("/usr/local/go")
    _tree(root, dirs=("src/runtime",), files=("bin/go", f"pkg/tool/{platform}_arm64/compile"))
    _tree(tmp_path, dirs=("/usr/local/var", "/home/dev/go/pkg/mod"))
    profile = detect_host(facts)
    assert "go" in profile.providers
    assert profile.read_dirs == (root.resolve(),)
    assert profile.path_tools == (root / "bin",)
    assert profile.child_path().split(os.pathsep)[0] == str(root / "bin")


@pytest.mark.parametrize(
    "files",
    [
        (),
        ("bin/go",),
        ("bin/go", "src/runtime/runtime.go"),
        ("bin/go", "pkg/tool/linux_amd64/compile"),
    ],
)
def test_missing_or_incomplete_go_install_is_skipped(
    tmp_path: Path, files: tuple[str, ...]
) -> None:
    facts = _facts(tmp_path, "linux", env={"GOROOT": str(tmp_path / "home/dev")})
    _tree(facts.path("/usr/local/go"), files=files)
    _tree(facts.home, dirs=("src/runtime",), files=("bin/go", "pkg/tool/linux_amd64/compile"))
    profile = detect_host(facts)
    assert "go" not in profile.providers
    assert profile.read_dirs == ()
    assert profile.path_tools == ()
    assert "GOROOT" not in profile.env


def test_go_does_not_grant_a_redirected_install_root(tmp_path: Path) -> None:
    facts = _facts(tmp_path, "darwin")
    _tree(facts.home, dirs=("src/runtime",), files=("bin/go", "pkg/tool/darwin_arm64/compile"))
    _tree(tmp_path, dirs=("/usr/local",))
    facts.path("/usr/local/go").symlink_to(facts.home)
    profile = detect_host(facts)
    assert "go" not in profile.providers
    assert facts.home.resolve() not in profile.read_dirs


def test_homebrew_go_keeps_its_own_root_with_official_go_also_installed(tmp_path: Path) -> None:
    facts = _facts(tmp_path, "darwin")
    root = facts.path("/usr/local/go")
    _tree(root, dirs=("src/runtime",), files=("bin/go", "pkg/tool/darwin_arm64/compile"))
    _tree(tmp_path, files=("/opt/homebrew/bin/brew", "/opt/homebrew/bin/go"))
    profile = detect_host(facts)
    bins = profile.child_path().split(os.pathsep)
    assert bins.index(str(facts.path("/opt/homebrew/bin"))) < bins.index(str(root / "bin"))
    assert "GOROOT" not in profile.env


# --- Node version managers ---------------------------------------------------------------------


def test_nvm_puts_the_default_node_on_the_path(tmp_path: Path) -> None:
    facts = _facts(tmp_path, "linux", os_release={"ID": "debian"})
    nvm = facts.home / ".nvm"
    for version in ("v20.11.0", "v22.3.0", "v24.18.0"):
        _tree(nvm, files=(f"versions/node/{version}/bin/node",))
    (nvm / "alias").mkdir()
    (nvm / "alias/default").write_text("22\n")
    profile = detect_host(facts)
    assert "node-managers" in profile.providers
    assert nvm / "versions/node/v22.3.0/bin" in profile.path_tools
    assert nvm.resolve() in profile.read_dirs


def test_nvm_without_a_default_uses_the_newest(tmp_path: Path) -> None:
    facts = _facts(tmp_path, "darwin")
    nvm = facts.home / ".nvm"
    for version in ("v9.11.2", "v18.20.0"):
        _tree(nvm, files=(f"versions/node/{version}/bin/node",))
    assert nvm / "versions/node/v18.20.0/bin" in detect_host(facts).path_tools


def test_volta_and_fnm_expose_their_bin(tmp_path: Path) -> None:
    facts = _facts(tmp_path, "linux", os_release={"ID": "debian"})
    _tree(
        facts.home,
        dirs=(
            ".volta/bin",
            ".local/share/fnm/node-versions",
            ".local/share/fnm/aliases/default/bin",
        ),
    )
    profile = detect_host(facts)
    assert facts.home / ".volta/bin" in profile.path_tools
    assert facts.home / ".local/share/fnm/aliases/default/bin" in profile.path_tools


# --- rustup ------------------------------------------------------------------------------------


def test_rustup_grants_toolchains_and_cargo_bin_only(tmp_path: Path) -> None:
    facts = _facts(tmp_path, "darwin")
    _tree(
        facts.home,
        files=(".cargo/bin/rustup", ".cargo/registry/index/x", ".rustup/settings.toml"),
        dirs=(".rustup/toolchains/stable/bin",),
    )
    profile = detect_host(facts)
    assert "rustup" in profile.providers
    assert (facts.home / ".cargo/bin").resolve() in profile.read_dirs
    assert (facts.home / ".rustup/toolchains").resolve() in profile.read_dirs
    # The registry is a cache the build env redirects to __deps__: never the host's.
    assert not any(
        str(p).startswith(str((facts.home / ".cargo/registry").resolve()))
        for p in profile.read_dirs
    )
    assert profile.env["RUSTUP_HOME"] == str(facts.home / ".rustup")
    assert facts.home / ".cargo/bin" in profile.path_tools


def test_cargo_without_rustup_is_not_detected(tmp_path: Path) -> None:
    facts = _facts(tmp_path, "darwin")
    _tree(facts.home, dirs=(".cargo/bin",))
    assert "rustup" not in detect_host(facts).providers


# --- uv-managed Python -------------------------------------------------------------------------


def test_uv_python_interpreters_go_on_the_path_after_system(tmp_path: Path) -> None:
    facts = _facts(tmp_path, "linux", os_release={"ID": "debian"})
    root = facts.home / ".local/share/uv/python"
    _tree(
        root, dirs=("cpython-3.12.12-linux-x86_64-gnu/bin", "cpython-3.13.3-linux-x86_64-gnu/bin")
    )
    profile = detect_host(facts)
    assert "uv-python" in profile.providers
    assert root.resolve() in profile.read_dirs
    # Newest first, after /usr/bin: a system Python still wins when one is installed.
    assert profile.path_after_system == (
        root / "cpython-3.13.3-linux-x86_64-gnu/bin",
        root / "cpython-3.12.12-linux-x86_64-gnu/bin",
    )
    parts = profile.child_path().split(os.pathsep)
    assert parts.index("/usr/bin") < parts.index(str(root / "cpython-3.13.3-linux-x86_64-gnu/bin"))


def test_uv_python_honours_its_install_dir_env(tmp_path: Path) -> None:
    custom = tmp_path / "pythons"
    _tree(custom, dirs=("cpython-3.12.12/bin",))
    facts = _facts(tmp_path, "darwin", env={"UV_PYTHON_INSTALL_DIR": str(custom)})
    assert custom.resolve() in detect_host(facts).read_dirs


# --- merging and PATH order --------------------------------------------------------------------


def test_child_path_orders_venv_tools_presystem_system_fallbacks(tmp_path: Path) -> None:
    for d in ("venv/bin", "brew/bin", "git/bin", "dev/usr/bin", "uv-py/bin"):
        (tmp_path / d).mkdir(parents=True)
    profile = merge(
        "macos",
        HostFacts(platform="darwin"),
        [
            ("macos", Contribution(path_before_system=(tmp_path / "dev/usr/bin",))),
            ("homebrew", Contribution(path_tools=(tmp_path / "brew/bin",))),
            ("uv-python", Contribution(path_after_system=(tmp_path / "uv-py/bin",))),
        ],
    )
    path = profile.child_path(
        first=(tmp_path / "venv/bin",), extra_tools=(tmp_path / "git/bin", tmp_path / "brew/bin")
    )
    assert path.split(os.pathsep) == [
        str(tmp_path / "venv/bin"),
        str(tmp_path / "brew/bin"),
        str(tmp_path / "git/bin"),
        str(tmp_path / "dev/usr/bin"),
        "/usr/bin",
        "/bin",
        str(tmp_path / "uv-py/bin"),
    ]


def test_merge_drops_missing_paths_and_keeps_the_first_ca(tmp_path: Path) -> None:
    _tree(tmp_path, dirs=("a",), files=("ca1.pem", "ca2.pem"))
    profile = merge(
        "linux",
        HostFacts(platform="linux"),
        [
            (
                "x",
                Contribution(
                    read_dirs=(tmp_path / "a", tmp_path / "missing"),
                    path_tools=(tmp_path / "missing-bin",),
                    ca_bundles=(tmp_path / "nope.pem", tmp_path / "ca1.pem", tmp_path / "ca2.pem"),
                ),
            )
        ],
    )
    assert profile.read_dirs == ((tmp_path / "a").resolve(),)
    assert profile.path_tools == ()
    assert profile.ca_bundle == (tmp_path / "ca1.pem").resolve()


def test_a_broken_toolchain_provider_is_skipped_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.sandbox.host import detect, toolchains

    def _boom(_facts: HostFacts) -> bool:
        raise RuntimeError("corrupt install")

    monkeypatch.setattr(
        detect,
        "TOOLCHAIN_PROVIDERS",
        (detect.Provider("broken", _boom, toolchains.homebrew_contribute),),
    )
    profile = detect.detect_host(_facts(tmp_path, "darwin"))
    assert profile.os_name == "macos"
    assert "broken" not in profile.providers
    assert any("broken: skipped (RuntimeError: corrupt install)" in w for w in profile.warnings)


def test_find_jdk_skips_a_failing_lookup(tmp_path: Path) -> None:
    jdk = tmp_path / "jdk"
    jdk.mkdir()

    def _raises(_release: int) -> Path | None:
        raise OSError("probe failed")

    profile = HostProfile(os_name="linux", jdk_lookups=(_raises, lambda _r: jdk))
    assert profile.find_jdk(17) == jdk
