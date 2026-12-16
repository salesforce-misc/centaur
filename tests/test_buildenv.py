"""Unit tests for the build-env orchestrator (``centaur.sandbox.buildenv``).

Covers :func:`prepare_build_env` (step order + presence-gated host lookup + JDK resolution), the
combined :func:`resolve_shell_env` output (pinned as ORDERED items, since ``_child_env`` hands the
child ``list(env.items())``), and the ``BuildEnvError`` whitespace refusals. Pure: no nono, no
network, no real ``java_home``/``keytool``.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from centaur.config import Settings
from centaur.sandbox import buildenv
from centaur.sandbox import host as host_pkg
from centaur.sandbox.buildenv import PackageIndexes
from centaur.sandbox.host import host_profile

# Test mirror URLs (operator-configured via [buildenv] -> PackageIndexes). With nothing configured,
# resolve_shell_env sets NO index env (each tool uses its public default).
MIRROR_PYPI = "https://mirror.example.com/pypi/simple"
MIRROR_NPM = "https://mirror.example.com/npm/"
_MIRROR = PackageIndexes(pypi_index=MIRROR_PYPI, npm_registry=MIRROR_NPM)
FILE_LOCK = "-Daether.syncContext.named.factory=file-lock"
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


# ---------------------------------------------------------------------------------------
# Package surface + import direction
# ---------------------------------------------------------------------------------------


def test_public_api_is_exactly_the_six_names() -> None:
    assert sorted(buildenv.__all__) == sorted(
        [
            "BuildEnv",
            "BuildEnvError",
            "PackageIndexes",
            "prepare_build_env",
            "resolve_shell_env",
            "ensure_deps_root",
        ]
    )
    assert "_PROXY_ROUTING_VARS" not in buildenv.__all__
    for name in buildenv.__all__:
        assert hasattr(buildenv, name), name


def test_proxy_routing_vars_route_through_the_proxy_without_its_token() -> None:
    assert isinstance(buildenv._PROXY_ROUTING_VARS, frozenset)
    assert "NONO_PROXY_TOKEN" not in buildenv._PROXY_ROUTING_VARS
    assert {"HTTP_PROXY", "HTTPS_PROXY"} <= buildenv._PROXY_ROUTING_VARS


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def test_buildenv_never_imports_the_runner_and_host_imports_no_sandbox_module() -> None:
    pkg_dir = Path(buildenv.__file__).parent
    expected = {"__init__.py", "_paths.py", "caches.py", "indexes.py", "hostconfig.py"}
    expected |= {"maven.py", "java.py"}
    assert expected <= {p.name for p in pkg_dir.glob("*.py")}
    for module in pkg_dir.glob("*.py"):
        imported = _imported_modules(module)
        assert "centaur.sandbox.runner" not in imported, module.name
        assert not any(m.startswith("centaur.sandbox.runner") for m in imported), module.name
    for module in Path(host_pkg.__file__).parent.glob("*.py"):
        imported = _imported_modules(module)
        outside = [
            m
            for m in imported
            if m.startswith("centaur.") and not m.startswith("centaur.sandbox.host")
        ]
        assert outside == [], module.name


# ---------------------------------------------------------------------------------------
# resolve_shell_env: golden ordered output
# ---------------------------------------------------------------------------------------


def _host_prefix() -> list[tuple[str, str]]:
    """The CA bundle + host env items this host contributes (empty where it has none)."""
    profile = host_profile()
    ca = profile.ca_bundle
    items = [("SSL_CERT_FILE", str(ca)), ("REQUESTS_CA_BUNDLE", str(ca))] if ca else []
    return [*items, *profile.env.items()]


def _truststore(deps: Path) -> Path:
    p12 = deps / "truststore" / "centaur-cacerts.p12"
    p12.parent.mkdir(parents=True, exist_ok=True)
    p12.write_bytes(b"p12")
    return p12


def _trust_flags(p12: Path) -> list[str]:
    return [
        f"-Djavax.net.ssl.trustStore={p12}",
        "-Djavax.net.ssl.trustStoreType=PKCS12",
        "-Djavax.net.ssl.trustStorePassword=changeit",
    ]


def _full_inputs(tmp_path: Path, scratch: Path) -> dict[str, Path]:
    jdk = tmp_path / "jdk-17" / "Contents" / "Home"
    jdk.mkdir(parents=True)
    settings_xml = scratch / "settings.xml"
    settings_xml.write_text("<settings/>")
    npmrc = scratch / "npmrc"
    npmrc.write_text("registry=https://registry.npmjs.org/\n")
    pipconf = scratch / "pip.conf"
    pipconf.write_text("[global]\n")
    return {
        "jdk": jdk,
        "settings": settings_xml,
        "npmrc": npmrc,
        "pipconf": pipconf,
    }


def test_resolve_shell_env_golden_ordered_items(
    tmp_path: Path, scratch: Path, deps_root: Path, fake_proxy: Any
) -> None:
    p12 = _truststore(deps_root)
    paths = _full_inputs(tmp_path, scratch)
    proxy = fake_proxy()

    env = buildenv.resolve_shell_env(
        scratch,
        proxy,
        deps_root=deps_root,
        java_home=paths["jdk"],
        maven_settings=paths["settings"],
        staged_configs=(("npm", paths["npmrc"]), ("pip", paths["pipconf"])),
        package_indexes=_MIRROR,
    )

    trust = _trust_flags(p12)
    maven_args = " ".join(
        [
            f"-Dmaven.repo.local={deps_root / 'm2'}",
            FILE_LOCK,
            *trust,
            "-s",
            str(paths["settings"]),
        ]
    )
    expected: list[tuple[str, str]] = [
        ("TMPDIR", str(scratch)),
        *_host_prefix(),
        ("HTTPS_PROXY", fake_proxy.url),
        ("HTTP_PROXY", fake_proxy.url),
        *((var, str(deps_root / sub)) for var, sub in CACHE_VARS),
        ("GOFLAGS", "-modcacherw"),
        ("UV_PYTHON_DOWNLOADS", "never"),
        ("UV_DEFAULT_INDEX", MIRROR_PYPI),
        ("npm_config_registry", MIRROR_NPM),
        ("JAVA_TOOL_OPTIONS", " ".join(trust)),
        ("MAVEN_ARGS", maven_args),
        ("JAVA_HOME", str(paths["jdk"])),
        ("NPM_CONFIG_USERCONFIG", str(paths["npmrc"])),
        ("PIP_CONFIG_FILE", str(paths["pipconf"])),
    ]
    assert list(env.items()) == expected
    assert "PIP_INDEX_URL" not in env
    assert "NONO_PROXY_TOKEN" not in env
    assert fake_proxy.token not in json.dumps(env)


def test_resolve_shell_env_sets_configured_pip_index_without_a_staged_pip_conf(
    tmp_path: Path, scratch: Path, deps_root: Path, fake_proxy: Any
) -> None:
    _truststore(deps_root)
    paths = _full_inputs(tmp_path, scratch)
    env = buildenv.resolve_shell_env(
        scratch,
        fake_proxy(),
        deps_root=deps_root,
        java_home=paths["jdk"],
        maven_settings=paths["settings"],
        staged_configs=(("npm", paths["npmrc"]),),
        package_indexes=_MIRROR,
    )
    assert env["PIP_INDEX_URL"] == MIRROR_PYPI
    assert env["NPM_CONFIG_USERCONFIG"] == str(paths["npmrc"])
    assert "PIP_CONFIG_FILE" not in env


def test_resolve_shell_env_sets_no_index_env_by_default(
    scratch: Path, deps_root: Path, fake_proxy: Any
) -> None:
    # Nothing configured in [buildenv]: each tool uses its public default, so centaur sets no index
    # env (only uv's never-download policy).
    env = buildenv.resolve_shell_env(scratch, fake_proxy(), deps_root=deps_root)
    assert "npm_config_registry" not in env
    assert "PIP_INDEX_URL" not in env
    assert "UV_DEFAULT_INDEX" not in env
    assert env["UV_PYTHON_DOWNLOADS"] == "never"


def test_resolve_shell_env_sets_configured_npm_registry_without_staged_configs(
    scratch: Path, deps_root: Path, fake_proxy: Any
) -> None:
    env = buildenv.resolve_shell_env(
        scratch, fake_proxy(), deps_root=deps_root, package_indexes=_MIRROR
    )
    assert env["npm_config_registry"] == MIRROR_NPM
    assert env["PIP_INDEX_URL"] == MIRROR_PYPI
    assert "NPM_CONFIG_USERCONFIG" not in env


def test_resolve_shell_env_sets_configured_npm_registry_alongside_a_staged_npmrc(
    scratch: Path, deps_root: Path, fake_proxy: Any
) -> None:
    # A staged .npmrc supplies _auth + scope mappings; it never suppresses the configured default.
    npmrc = scratch / "npmrc"
    npmrc.write_text("@acme:registry=https://mirror.example/\n")
    env = buildenv.resolve_shell_env(
        scratch,
        fake_proxy(),
        deps_root=deps_root,
        staged_configs=(("npm", npmrc),),
        package_indexes=_MIRROR,
    )
    assert env["npm_config_registry"] == MIRROR_NPM
    assert env["NPM_CONFIG_USERCONFIG"] == str(npmrc)
    assert env["UV_DEFAULT_INDEX"] == MIRROR_PYPI
    assert list(env.items())[-1] == ("PIP_INDEX_URL", MIRROR_PYPI)


def test_resolve_shell_env_never_emits_settings_security(
    tmp_path: Path, scratch: Path, deps_root: Path, fake_proxy: Any
) -> None:
    # Plaintext-only posture: the master key is never staged, so -Dsettings.security is never added.
    paths = _full_inputs(tmp_path, scratch)
    env = buildenv.resolve_shell_env(
        scratch, fake_proxy(), deps_root=deps_root, maven_settings=paths["settings"]
    )
    assert "-Dsettings.security" not in env["MAVEN_ARGS"]


def test_resolve_shell_env_without_deps_root_has_no_build_keys(
    scratch: Path, fake_proxy: Any
) -> None:
    env = buildenv.resolve_shell_env(scratch, fake_proxy())
    proxy_routed = [k for k in fake_proxy().env_vars() if k in buildenv._PROXY_ROUTING_VARS]
    assert list(env.items()) == [
        ("TMPDIR", str(scratch)),
        *_host_prefix(),
        *((k, fake_proxy.url) for k in proxy_routed),
    ]
    for var in (*(v for v, _ in CACHE_VARS), "GOFLAGS", "MAVEN_ARGS", "JAVA_TOOL_OPTIONS"):
        assert var not in env, var
    for var in ("UV_DEFAULT_INDEX", "UV_PYTHON_DOWNLOADS", "PIP_INDEX_URL", "JAVA_HOME"):
        assert var not in env, var
    assert "npm_config_registry" not in env
    assert "NONO_PROXY_TOKEN" not in env


def test_resolve_shell_env_passes_through_exactly_the_routing_vars(
    scratch: Path, deps_root: Path, fake_proxy: Any
) -> None:
    class _WideProxy:
        def env_vars(self) -> dict[str, str]:
            return {
                "HTTPS_PROXY": "http://p",
                "NO_PROXY": "localhost",
                "NONO_PROXY_TOKEN": "secret",
                "SOME_OTHER_VAR": "x",
            }

        def sandbox_env(self) -> list[tuple[str, str]]:
            return []

    env = buildenv.resolve_shell_env(scratch, _WideProxy(), deps_root=deps_root)  # type: ignore[arg-type]
    assert env["HTTPS_PROXY"] == "http://p"
    assert env["NO_PROXY"] == "localhost"
    assert "NONO_PROXY_TOKEN" not in env
    assert "SOME_OTHER_VAR" not in env


def test_resolve_shell_env_omits_truststore_and_maven_flags_when_absent(
    scratch: Path, deps_root: Path, fake_proxy: Any
) -> None:
    env = buildenv.resolve_shell_env(
        scratch, fake_proxy(), deps_root=deps_root, package_indexes=_MIRROR
    )
    assert env["MAVEN_ARGS"] == f"-Dmaven.repo.local={deps_root / 'm2'} {FILE_LOCK}"
    assert "JAVA_TOOL_OPTIONS" not in env
    assert "JAVA_HOME" not in env
    assert env["PIP_INDEX_URL"] == MIRROR_PYPI


# ---------------------------------------------------------------------------------------
# resolve_shell_env: whitespace refusals (MAVEN_ARGS/JAVA_TOOL_OPTIONS can't quote)
# ---------------------------------------------------------------------------------------


def test_resolve_shell_env_rejects_space_in_deps_root(
    tmp_path: Path, scratch: Path, fake_proxy: Any
) -> None:
    deps = (tmp_path / "state dir" / "__deps__").resolve()
    deps.mkdir(parents=True, exist_ok=True)
    with pytest.raises(buildenv.BuildEnvError, match="whitespace"):
        buildenv.resolve_shell_env(scratch, fake_proxy(), deps_root=deps)


def test_resolve_shell_env_rejects_space_in_maven_settings_path(
    tmp_path: Path, deps_root: Path, fake_proxy: Any
) -> None:
    scratch = (tmp_path / "scratch dir").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    settings_xml = scratch / "settings.xml"
    settings_xml.write_text("<settings/>")
    with pytest.raises(buildenv.BuildEnvError, match="whitespace"):
        buildenv.resolve_shell_env(
            scratch, fake_proxy(), deps_root=deps_root, maven_settings=settings_xml
        )


def test_resolve_shell_env_rejects_space_in_truststore_path(
    tmp_path: Path, scratch: Path, fake_proxy: Any
) -> None:
    deps = (tmp_path / "has space" / "__deps__").resolve()
    _truststore(deps)
    with pytest.raises(buildenv.BuildEnvError, match="JDK truststore"):
        buildenv.resolve_shell_env(scratch, fake_proxy(), deps_root=deps)


# ---------------------------------------------------------------------------------------
# prepare_build_env: step order (recorders patched on the package, no raising=False)
# ---------------------------------------------------------------------------------------


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for var in ("NPM_CONFIG_USERCONFIG", "PIP_CONFIG_FILE", "M2_HOME", "MAVEN_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(buildenv, "ensure_jdk_truststore", lambda *_a, **_k: None)
    return home


@pytest.fixture
def recorded_steps(
    monkeypatch: pytest.MonkeyPatch, build_settings: Settings, isolated_home: Path
) -> Callable[[Path | None], list[tuple[Any, ...]]]:
    """Patch the four collaborators with recorders; returns a setter for the faked java_home."""
    calls: list[tuple[Any, ...]] = []
    state: dict[str, Path | None] = {"java_home": None}

    def _release(worktree: Path) -> int | None:
        # The deps root is created before any release lookup.
        calls.append(("release", build_settings.deps_dir.is_dir()))
        return 17

    def _java_home(release: int | None) -> Path | None:
        calls.append(("java_home", release))
        return state["java_home"]

    def _truststore(deps_root: Path, java_home: Path | None) -> Path | None:
        calls.append(("truststore", deps_root, java_home))
        return None

    def _locate(override_var: str | None, default_rels: Any, **_k: Any) -> Path | None:
        calls.append(("locate", override_var, tuple(default_rels)))
        return None

    monkeypatch.setattr(buildenv, "pom_java_release", _release)
    monkeypatch.setattr(buildenv, "_java_home", _java_home)
    monkeypatch.setattr(buildenv, "ensure_jdk_truststore", _truststore)
    monkeypatch.setattr(buildenv, "locate_host_config", _locate)

    def _set(java_home: Path | None) -> list[tuple[Any, ...]]:
        state["java_home"] = java_home
        return calls

    return _set


def test_prepare_build_env_runs_steps_in_order_for_a_maven_build(
    tmp_path: Path,
    build_settings: Settings,
    maven_worktree: Path,
    recorded_steps: Callable[[Path | None], list[tuple[Any, ...]]],
) -> None:
    jdk = tmp_path / "jdk"
    jdk.mkdir()
    calls = recorded_steps(jdk)
    env = buildenv.prepare_build_env(build_settings, maven_worktree)
    deps = build_settings.deps_dir
    assert calls == [
        ("release", True),
        ("java_home", 17),
        ("truststore", deps, jdk),
        ("locate", None, (".m2/settings.xml",)),
        ("locate", "NPM_CONFIG_USERCONFIG", (".npmrc",)),
        (
            "locate",
            "PIP_CONFIG_FILE",
            (
                ".config/pip/pip.conf",
                "Library/Application Support/pip/pip.conf",
                ".pip/pip.conf",
            ),
        ),
    ]
    assert env.maven_build is True
    assert env.java_home == jdk
    assert env.deps_root == deps


def test_prepare_build_env_skips_truststore_without_jdk_or_pom(
    tmp_path: Path,
    build_settings: Settings,
    recorded_steps: Callable[[Path | None], list[tuple[Any, ...]]],
) -> None:
    calls = recorded_steps(None)
    wt = tmp_path / "wt"
    wt.mkdir()
    env = buildenv.prepare_build_env(build_settings, wt)
    steps = [c[0] for c in calls]
    assert "truststore" not in steps
    # No Maven build -> no ~/.m2 lookups; only the npm/pip lookups follow the JDK lookup.
    assert [c[1] for c in calls if c[0] == "locate"] == ["NPM_CONFIG_USERCONFIG", "PIP_CONFIG_FILE"]
    assert steps[:2] == ["release", "java_home"]
    assert env.maven_build is False


def test_prepare_build_env_builds_truststore_for_maven_without_jdk(
    build_settings: Settings,
    maven_worktree: Path,
    recorded_steps: Callable[[Path | None], list[tuple[Any, ...]]],
) -> None:
    calls = recorded_steps(None)
    buildenv.prepare_build_env(build_settings, maven_worktree)
    assert ("truststore", build_settings.deps_dir, None) in calls
    steps = [c[0] for c in calls]
    assert steps.index("java_home") < steps.index("truststore") < steps.index("locate")


def test_prepare_build_env_takes_no_guide_release(build_settings: Settings) -> None:
    # The root pom is the sole JDK source: there is no guide-supplied java_release parameter.
    import inspect

    params = list(inspect.signature(buildenv.prepare_build_env).parameters)
    assert params == ["settings", "worktree"]


# ---------------------------------------------------------------------------------------
# prepare_build_env: presence-gated host lookup + JDK resolution
# ---------------------------------------------------------------------------------------


def test_prepare_build_env_with_no_host_config(
    tmp_path: Path,
    isolated_home: Path,
    build_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(buildenv, "_java_home", lambda _release: None)
    wt = tmp_path / "wt"
    wt.mkdir()
    env = buildenv.prepare_build_env(build_settings, wt)
    assert isinstance(env, buildenv.BuildEnv)
    assert env.deps_root == build_settings.deps_dir
    assert build_settings.deps_dir.is_dir()
    assert env.java_home is None
    assert env.maven_build is False
    assert env.host_maven_settings is None
    assert tuple(env.host_configs) == ()


def test_prepare_build_env_locates_host_configs_and_maven(
    tmp_path: Path,
    isolated_home: Path,
    build_settings: Settings,
    maven_worktree: Path,
    host_settings: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_settings.write(isolated_home)
    (isolated_home / ".npmrc").write_text("x")
    pipconf = tmp_path / "custom-pip.conf"
    pipconf.write_text("[global]\n")
    monkeypatch.setenv("PIP_CONFIG_FILE", str(pipconf))
    monkeypatch.setattr(buildenv, "_java_home", lambda _release: None)
    env = buildenv.prepare_build_env(build_settings, maven_worktree)
    assert env.maven_build is True
    assert env.host_maven_settings == isolated_home / ".m2" / "settings.xml"
    assert dict(env.host_configs) == {"npm": isolated_home / ".npmrc", "pip": pipconf}
    assert env.host_config_reused == ("maven", "npm", "pip")


def test_prepare_build_env_maven_uses_only_home_m2_settings(
    tmp_path: Path,
    isolated_home: Path,
    build_settings: Settings,
    maven_worktree: Path,
    host_settings: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Global install settings ($M2_HOME/conf) are NOT reused: Maven reads them itself.
    m2_home = tmp_path / "maven"
    (m2_home / "conf").mkdir(parents=True)
    (m2_home / "conf" / "settings.xml").write_text(host_settings.xml)
    monkeypatch.setenv("M2_HOME", str(m2_home))
    monkeypatch.setenv("MAVEN_HOME", str(m2_home))
    monkeypatch.setattr(buildenv, "_java_home", lambda _release: None)
    env = buildenv.prepare_build_env(build_settings, maven_worktree)
    assert env.host_maven_settings is None


@pytest.mark.parametrize(
    ("prop", "expected"),
    [
        ("<maven.compiler.release>17</maven.compiler.release>", 17),
        ("<maven.compiler.target>11</maven.compiler.target>", 11),
        ("<maven.compiler.source>21</maven.compiler.source>", 21),
    ],
)
def test_prepare_build_env_resolves_java_release_from_the_pom_only(
    tmp_path: Path,
    isolated_home: Path,
    build_settings: Settings,
    write_pom: Callable[[Path, str], Path],
    monkeypatch: pytest.MonkeyPatch,
    prop: str,
    expected: int,
) -> None:
    jdk = tmp_path / "jdk"
    jdk.mkdir()
    asked: list[int | None] = []

    def _fake_java_home(release: int | None) -> Path | None:
        asked.append(release)
        return jdk if release is not None else None

    monkeypatch.setattr(buildenv, "_java_home", _fake_java_home)
    wt = write_pom(tmp_path / "wt", f"    {prop}")
    env = buildenv.prepare_build_env(build_settings, wt)
    assert asked == [expected]
    assert env.java_home == jdk
