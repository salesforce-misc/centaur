"""Runner-side integration tests for the build env: :meth:`AgentTurnRunner.run` staging + secret
containment, and the ``_build_capabilities`` grants (pure; no real nono exec, no network).

The runner's proxy is faked (``start_proxy``/``is_supported`` monkeypatched) and ``sandboxed_exec``
is replaced by a recorder, so :meth:`AgentTurnRunner.run` is exercised end-to-end in the parent
without starting a sandbox. The build env itself is tested in ``test_buildenv*.py``.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from centaur.config import ResolvedSandboxPolicy
from centaur.sandbox import buildenv, runner
from centaur.sandbox.buildenv import PackageIndexes
from centaur.sandbox.runner import AgentTurn, AgentTurnRunner

# Test mirror registry an operator would configure in [buildenv].npm_registry.
MIRROR_NPM = "https://mirror.example.com/npm/"
_IDX = PackageIndexes(npm_registry=MIRROR_NPM)


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _turn(**kw: Any) -> AgentTurn:
    base: dict[str, Any] = {"module": "m", "model_api_key": "k"}
    base.update(kw)
    return AgentTurn(**base)


def test_runner_imports_shared_names_rather_than_defining_them() -> None:
    from centaur.sandbox import host
    from centaur.sandbox.buildenv import hostconfig, maven

    assert runner._PROXY_ROUTING_VARS is buildenv._PROXY_ROUTING_VARS
    assert runner.resolve_shell_env is buildenv.resolve_shell_env
    assert runner._stage_maven_settings is maven._stage_maven_settings
    assert runner._stage_host_configs is hostconfig._stage_host_configs
    assert runner.host_profile is host.host_profile
    for name in ("_confined_env", "_child_env", "_turn_shell_env", "_build_capabilities"):
        assert callable(getattr(runner, name)), name


def test_workflows_import_the_build_env_from_buildenv() -> None:
    from centaur.workflows import implement, verify

    for module in (implement, verify):
        assert module.prepare_build_env is buildenv.prepare_build_env
        assert module.BuildEnv is buildenv.BuildEnv


# ---------------------------------------------------------------------------------------
# AgentTurnRunner.run: staging + secret containment (fake proxy, recorded exec)
# ---------------------------------------------------------------------------------------


class _ExecResult:
    exit_code = 0
    stdout = b""
    stderr = b""

    def session_diagnostics(self) -> dict[str, Any]:
        return {"denials": []}


@pytest.fixture
def fake_exec(monkeypatch: pytest.MonkeyPatch, fake_proxy: Any) -> dict[str, Any]:
    """Run ``AgentTurnRunner.run`` with a fake proxy and a recorded (never-executed) child."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr(runner, "is_supported", lambda: True)
    monkeypatch.setattr(runner, "start_proxy", lambda _config: fake_proxy())
    monkeypatch.setattr(runner, "_build_capabilities", lambda *a, **k: None)

    def _exec(caps: Any, argv: list[str], **kw: Any) -> _ExecResult:
        scratch = Path(kw["cwd"])
        seen["env"] = dict(kw["env"])
        seen["files"] = {
            p.name: (p.read_text(), _mode(p)) for p in scratch.iterdir() if p.is_file()
        }
        return _ExecResult()

    monkeypatch.setattr(runner, "sandboxed_exec", _exec)
    return seen


def test_run_stages_maven_settings_and_keeps_host_secrets_out_of_shell_env(
    tmp_path: Path,
    deps_root: Path,
    scratch: Path,
    maven_worktree: Path,
    host_settings: Any,
    fake_proxy: Any,
    fake_exec: dict[str, Any],
) -> None:
    wt = maven_worktree
    turn = _turn(
        read_roots=(wt,),
        write_roots=(wt,),
        target_worktree=wt,
        deps_root=deps_root,
        maven_build=True,
        host_maven_settings=host_settings.write(tmp_path / "home"),
    )
    r = AgentTurnRunner("gw.example")
    try:
        r.run(turn, {"stage": "implement"}, scratch=scratch)
    finally:
        r.close()

    # The merged settings.xml is in scratch (0600) and carries the proxy token, but never the host
    # artifact-repository password (that reaches nono only as a credential route).
    settings_body, settings_mode = fake_exec["files"]["settings.xml"]
    assert settings_mode == 0o600
    assert fake_proxy.token in settings_body
    assert host_settings.password not in settings_body

    # The fake proxy has no token in its URLs. Real routing URLs carry the local session token.
    job = json.loads(fake_exec["files"]["input.json"][0])
    shell_env = job["_shell_env"]
    assert "NONO_PROXY_TOKEN" not in shell_env
    assert fake_proxy.token not in json.dumps(job)
    assert host_settings.password not in json.dumps(job)
    assert f"-s {scratch / 'settings.xml'}" in shell_env["MAVEN_ARGS"]
    assert f"-Dmaven.repo.local={deps_root / 'm2'}" in shell_env["MAVEN_ARGS"]
    assert f"-Djava.io.tmpdir={scratch}" in shell_env["JAVA_TOOL_OPTIONS"].split()

    # The process env carries the SAME shell-safe values as the payload (one source, no drift).
    proc_env = fake_exec["env"]
    for key, value in shell_env.items():
        assert proc_env[key] == value, key
    # Neither value belongs in the Maven arguments or Java tool options.
    for var in ("MAVEN_ARGS", "JAVA_TOOL_OPTIONS"):
        assert fake_proxy.token not in proc_env.get(var, "")
    assert not any(host_settings.password in v for v in proc_env.values())

    # The same fake proxy gives the same result when resolving the environment directly.
    direct = buildenv.resolve_shell_env(
        scratch, fake_proxy(), deps_root=deps_root, maven_settings=scratch / "settings.xml"
    )
    assert fake_proxy.token not in json.dumps(direct)
    assert host_settings.password not in json.dumps(direct)


def test_run_never_stages_settings_security(
    tmp_path: Path,
    deps_root: Path,
    scratch: Path,
    maven_worktree: Path,
    host_settings: Any,
    fake_exec: dict[str, Any],
) -> None:
    # Plaintext-only posture: even with a host settings-security.xml present, it is never staged and
    # MAVEN_ARGS carries no -Dsettings.security.
    host = host_settings.write(tmp_path / "home")
    (host.parent / "settings-security.xml").write_text(
        "<settingsSecurity><master>SECRET-master</master></settingsSecurity>"
    )
    wt = maven_worktree
    turn = _turn(
        read_roots=(wt,),
        write_roots=(wt,),
        target_worktree=wt,
        deps_root=deps_root,
        maven_build=True,
        host_maven_settings=host,
    )
    r = AgentTurnRunner("gw.example")
    try:
        r.run(turn, {"stage": "implement"}, scratch=scratch)
    finally:
        r.close()
    assert "settings-security.xml" not in fake_exec["files"]
    job = json.loads(fake_exec["files"]["input.json"][0])
    assert "-Dsettings.security" not in job["_shell_env"]["MAVEN_ARGS"]
    assert "SECRET-master" not in json.dumps(fake_exec["files"])


def test_run_without_maven_build_writes_no_settings(
    deps_root: Path, scratch: Path, fake_exec: dict[str, Any]
) -> None:
    r = AgentTurnRunner("gw.example")
    try:
        r.run(_turn(deps_root=deps_root), {"stage": "implement"}, scratch=scratch)
    finally:
        r.close()
    assert "settings.xml" not in fake_exec["files"]
    job = json.loads(fake_exec["files"]["input.json"][0])
    assert "-s " not in job["_shell_env"]["MAVEN_ARGS"]
    assert job["_shell_env"]["UV_CACHE_DIR"] == str(deps_root / "uv")


def test_run_stages_credential_free_host_npm_and_pip_config(
    tmp_path: Path, deps_root: Path, scratch: Path, fake_exec: dict[str, Any]
) -> None:
    npmrc = tmp_path / "host.npmrc"
    npmrc.write_text(
        "@corp:registry=https://registry.example/npm/\n//registry.example/:_authToken=npm-SECRET\n"
    )
    pipconf = tmp_path / "host-pip.conf"
    pipconf.write_text("[global]\nindex-url = https://u:pip-SECRET@nx.example/pypi/simple\n")
    turn = _turn(
        deps_root=deps_root,
        host_configs=(("npm", npmrc), ("pip", pipconf)),
        package_indexes=_IDX,
    )
    r = AgentTurnRunner("gw.example")
    try:
        r.run(turn, {"stage": "implement"}, scratch=scratch)
    finally:
        r.close()

    files = fake_exec["files"]
    npm_body, npm_mode = files["npmrc"]
    pip_body, pip_mode = files["pip.conf"]
    assert npm_mode == pip_mode == 0o600
    assert "@corp:registry=https://registry.example/npm/" in npm_body
    assert "npm-SECRET" not in npm_body
    assert "https://nx.example/pypi/simple" in pip_body
    assert "pip-SECRET" not in pip_body
    env = fake_exec["env"]
    assert env["NPM_CONFIG_USERCONFIG"] == str(scratch / "npmrc")
    assert env["PIP_CONFIG_FILE"] == str(scratch / "pip.conf")
    assert "PIP_INDEX_URL" not in env  # the staged pip.conf owns pip's index
    job = json.loads(files["input.json"][0])
    assert job["_shell_env"]["NPM_CONFIG_USERCONFIG"] == str(scratch / "npmrc")
    # npm's default registry is the configured one; the staged .npmrc only adds auth/scopes.
    assert env["npm_config_registry"] == MIRROR_NPM
    assert job["_shell_env"]["npm_config_registry"] == MIRROR_NPM
    assert env["COREPACK_NPM_REGISTRY"] == MIRROR_NPM.rstrip("/")
    assert job["_shell_env"]["COREPACK_NPM_REGISTRY"] == MIRROR_NPM.rstrip("/")
    # No credential reaches the payload or the process env either.
    for secret in ("npm-SECRET", "pip-SECRET"):
        assert secret not in json.dumps(job)
        assert not any(secret in v for v in env.values())


def test_run_without_host_configs_stages_nothing(
    deps_root: Path, scratch: Path, fake_exec: dict[str, Any]
) -> None:
    r = AgentTurnRunner("gw.example")
    try:
        r.run(
            _turn(deps_root=deps_root, package_indexes=_IDX),
            {"stage": "implement"},
            scratch=scratch,
        )
    finally:
        r.close()
    assert "npmrc" not in fake_exec["files"]
    assert "pip.conf" not in fake_exec["files"]
    assert "NPM_CONFIG_USERCONFIG" not in fake_exec["env"]
    assert "PIP_CONFIG_FILE" not in fake_exec["env"]
    assert fake_exec["env"]["npm_config_registry"] == MIRROR_NPM


# ---------------------------------------------------------------------------------------
# _build_capabilities: __deps__ READ_WRITE, JDK READ (recording CapabilitySet; no real proxy)
# ---------------------------------------------------------------------------------------


class _RecordingCaps:
    def __init__(self) -> None:
        self.paths: list[tuple[str, Any]] = []

    def allow_path(self, path: str, mode: Any) -> None:
        self.paths.append((str(path), mode))

    def allow_file(self, path: str, mode: Any) -> None:
        self.paths.append((str(path), mode))

    def proxy_only(self, _proxy: Any) -> None:
        pass

    def allow_localhost_port(self, _port: int) -> None:
        pass


@pytest.fixture
def recorded_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "CapabilitySet", _RecordingCaps)


def test_build_capabilities_grants_deps_rw_and_java_home_read(
    tmp_path: Path, deps_root: Path, scratch: Path, fake_proxy: Any, recorded_caps: None
) -> None:
    jdk = (tmp_path / "jdk").resolve()
    jdk.mkdir()
    caps = runner._build_capabilities(
        _turn(deps_root=deps_root, java_home=jdk),
        scratch,
        fake_proxy(),
    )
    grants = dict(caps.paths)  # type: ignore[attr-defined]
    assert grants[str(deps_root)] == runner.AccessMode.READ_WRITE
    assert grants[str(jdk)] == runner.AccessMode.READ
    assert grants[str(scratch)] == runner.AccessMode.READ_WRITE


def test_build_capabilities_without_deps_or_jdk_grants_neither(
    tmp_path: Path, deps_root: Path, scratch: Path, fake_proxy: Any, recorded_caps: None
) -> None:
    # A plan-profile turn carries neither field, so it gets neither grant.
    jdk = (tmp_path / "jdk").resolve()
    jdk.mkdir()
    caps = runner._build_capabilities(_turn(), scratch, fake_proxy())
    granted = {p for p, _ in caps.paths}  # type: ignore[attr-defined]
    assert str(deps_root) not in granted
    assert str(jdk) not in granted


def test_build_capabilities_no_longer_grants_the_host_uv_data_dir(
    tmp_path: Path,
    deps_root: Path,
    scratch: Path,
    fake_proxy: Any,
    recorded_caps: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uv_data = (tmp_path / "xdg" / "uv").resolve()
    uv_data.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(uv_data / "python"))
    caps = runner._build_capabilities(_turn(deps_root=deps_root), scratch, fake_proxy())
    granted = [p for p, _ in caps.paths]  # type: ignore[attr-defined]
    assert not any(p == str(uv_data) or p.startswith(str(uv_data) + os.sep) for p in granted)


# ---------------------------------------------------------------------------------------
# Credential routes, intercept CA and build-turn trust (fake intercepting proxy)
# ---------------------------------------------------------------------------------------

_CA_VARS = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS", "CURL_CA_BUNDLE")
_ALL_CA_VARS = (*_CA_VARS, "GIT_SSL_CAINFO")
_SYSTEM_ROOT = "-----BEGIN CERTIFICATE-----\nMIIBsystemroot\n-----END CERTIFICATE-----\n"
_NPM_VALUE = "npm-ROUTE-SECRET"
_MVN_VALUE = "bXZuOm12bi1ST1VURS1TRUNSRVQ="  # base64 of mvn:mvn-ROUTE-SECRET


class _InterceptProxy:
    """nono's handle: with routes, CA env vars name ``<ca_dir>/intercept-ca.pem``; else none."""

    token = "proxy-TOKEN-secret"

    def __init__(self, bundle: Path | None, diagnostics: list[dict[str, str]]) -> None:
        self.bundle = bundle
        self._diagnostics = diagnostics

    def env_vars(self) -> dict[str, str]:
        env = {"HTTPS_PROXY": "http://127.0.0.1:1", "NONO_PROXY_TOKEN": self.token}
        if self.bundle is not None:
            env.update({var: str(self.bundle) for var in _ALL_CA_VARS})
        return env

    def diagnostics(self) -> list[dict[str, str]]:
        return list(self._diagnostics)

    def sandbox_env(self) -> list[tuple[str, str]]:
        return list(self.env_vars().items())

    def credential_env_vars(self) -> dict[str, str]:
        return {}

    def shutdown(self) -> None:
        pass


@pytest.fixture
def intercepting(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake ProxyConfig/start_proxy (a fresh CA per start) plus recorded exec and caps."""
    seen: dict[str, Any] = {"starts": 0, "diagnostics": []}
    monkeypatch.setattr(runner, "is_supported", lambda: True)
    monkeypatch.setattr(runner, "ProxyConfig", lambda **kw: kw)
    monkeypatch.setattr(runner, "CapabilitySet", _RecordingCaps)

    def _start(config: dict[str, Any]) -> _InterceptProxy:
        # Like nono: route credentials are read now; the CA is minted only when routes exist.
        seen["config"] = config
        seen["starts"] += 1
        seen["keys"] = {}
        for route in config["routes"]:
            path = _key_path(route)
            seen["keys"][path] = (path.read_text(), _mode(path))
        if not config["routes"]:
            return _InterceptProxy(None, seen["diagnostics"])
        ca_dir = Path(config["intercept_ca_dir"])
        ca_dir.mkdir(parents=True, exist_ok=True)
        n = seen["starts"]
        ca = f"-----BEGIN CERTIFICATE-----\nMIIBintercept{n}\n-----END CERTIFICATE-----\n"
        seen["ca"] = ca
        (ca_dir / "intercept-ca.pem").write_text(_SYSTEM_ROOT + ca)
        return _InterceptProxy(ca_dir / "intercept-ca.pem", seen["diagnostics"])

    monkeypatch.setattr(runner, "start_proxy", _start)

    def _exec(caps: Any, argv: list[str], **kw: Any) -> _ExecResult:
        scratch = Path(kw["cwd"])
        seen["env"] = dict(kw["env"])
        seen["grants"] = list(caps.paths)
        seen["files"] = {p.name: p.read_text() for p in scratch.iterdir() if p.is_file()}
        return _ExecResult()

    monkeypatch.setattr(runner, "sandboxed_exec", _exec)
    return seen


def _credential_routes() -> list[Any]:
    from centaur.sandbox.buildenv.credentials import CredentialRoute

    return [
        CredentialRoute(
            ecosystem="npm",
            host="reg.example",
            path_prefix="/npm/group",
            kind="bearer",
            value=_NPM_VALUE,
        ),
        CredentialRoute(
            ecosystem="maven",
            host="repo.example.com",
            path_prefix="/repository/public",
            kind="basic",
            value=_MVN_VALUE,
        ),
    ]


def _route_runner(state_dir: Path) -> AgentTurnRunner:
    return AgentTurnRunner(
        "gw.example",
        credential_routes=_credential_routes(),
        build_state_dir=state_dir,
    )


def _key_path(route: Any) -> Path:
    key = route.credential_key
    assert key.startswith("file://"), key
    return Path(key.removeprefix("file://"))


def _under(path: Path, root: str) -> bool:
    resolved = path.resolve()
    granted = Path(root).resolve()
    return resolved == granted or granted in resolved.parents


@pytest.fixture
def state_dir(tmp_path: Path) -> Path:
    state = (tmp_path / "state").resolve()
    state.mkdir()
    return state


@pytest.fixture
def repo_deps(state_dir: Path) -> Path:
    deps = state_dir / "__deps__" / "acme__foo"
    deps.mkdir(parents=True)
    return deps


@pytest.fixture
def state_scratch(state_dir: Path) -> Path:
    scratch = state_dir / "scratch" / "turn-1"
    scratch.mkdir(parents=True)
    return scratch


def test_runner_starts_one_get_head_route_per_credential_with_interception(
    state_dir: Path, intercepting: dict[str, Any]
) -> None:
    r = _route_runner(state_dir)
    try:
        config = intercepting["config"]
        assert config["intercept_ca_dir"]
        routes = config["routes"]
        assert len(routes) == 2
        by_host = {urlsplit(route.upstream).hostname: route for route in routes}
        assert set(by_host) == {"reg.example", "repo.example.com"}
        npm, mvn = by_host["reg.example"], by_host["repo.example.com"]
        # Injection is scoped to reads on the registry path, never writes.
        assert sorted(npm.endpoint_rules) == [("GET", "/npm/group/**"), ("HEAD", "/npm/group/**")]
        assert sorted(mvn.endpoint_rules) == [
            ("GET", "/repository/public/**"),
            ("HEAD", "/repository/public/**"),
        ]
        assert npm.inject_header == "Authorization"
        assert npm.credential_format == "Bearer {}"
        assert mvn.credential_format == "Basic {}"
        # No reverse-mode URL rewriting: the upstream is the bare registry host.
        assert urlsplit(npm.upstream).path in ("", "/")
        assert npm.path_replacement is None
        # The credential reaches nono only through a parent-only file (as read at start).
        for route, value in ((npm, _NPM_VALUE), (mvn, _MVN_VALUE)):
            assert intercepting["keys"][_key_path(route)] == (value, 0o600)
    finally:
        r.close()


def test_runner_never_passes_a_credential_through_its_own_environment(
    state_dir: Path, intercepting: dict[str, Any]
) -> None:
    r = _route_runner(state_dir)
    try:
        assert not any(_NPM_VALUE in v or _MVN_VALUE in v for v in os.environ.values())
        for route in intercepting["config"]["routes"]:
            assert _NPM_VALUE not in route.credential_key
            assert route.env_var is None
    finally:
        r.close()


def test_credential_files_are_outside_every_turn_grant_and_never_outlive_start(
    tmp_path: Path,
    state_dir: Path,
    repo_deps: Path,
    state_scratch: Path,
    intercepting: dict[str, Any],
) -> None:
    wt = (tmp_path / "wt").resolve()
    wt.mkdir()
    turn = _turn(read_roots=(wt,), write_roots=(wt,), target_worktree=wt, deps_root=repo_deps)
    r = _route_runner(state_dir)
    try:
        r.run(turn, {"stage": "implement"}, scratch=state_scratch)
        keys = [_key_path(route) for route in intercepting["config"]["routes"]]
        ca_dir = Path(intercepting["config"]["intercept_ca_dir"])
        for granted, _access in intercepting["grants"]:
            for key in keys:
                assert not _under(key, granted), (key, granted)
            # nono's CA dir (it holds the CA nono signs with) is never granted either.
            assert not _under(ca_dir / "intercept-ca.pem", granted), granted
        assert not any(key.exists() for key in keys)
    finally:
        r.close()
    assert not any(key.parent.exists() for key in keys)


def test_credential_files_are_deleted_as_soon_as_the_proxy_has_started(
    state_dir: Path, intercepting: dict[str, Any]
) -> None:
    r = _route_runner(state_dir)
    try:
        keys = [_key_path(route) for route in intercepting["config"]["routes"]]
        assert set(keys) == set(intercepting["keys"])
        assert not any(key.exists() for key in keys)
        assert not any(p.is_file() for p in (state_dir / "proxy").rglob("*"))
    finally:
        r.close()


def test_credential_files_are_deleted_when_the_proxy_fails_to_start(
    state_dir: Path, intercepting: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    keys: list[Path] = []

    def _fail(config: dict[str, Any]) -> Any:
        keys.extend(_key_path(route) for route in config["routes"])
        raise RuntimeError("proxy failed")

    monkeypatch.setattr(runner, "start_proxy", _fail)
    with pytest.raises(RuntimeError):
        _route_runner(state_dir)
    assert keys
    assert not any(key.exists() for key in keys)
    assert not any((state_dir / "proxy").iterdir())


# ---------------------------------------------------------------------------------------
# Proxy worker threads: TOKIO_WORKER_THREADS is set only while start_proxy runs
# ---------------------------------------------------------------------------------------

_TOKIO = "TOKIO_WORKER_THREADS"


@pytest.fixture
def plain_proxy_env(monkeypatch: pytest.MonkeyPatch, fake_proxy: Any) -> list[str | None]:
    """Fake plain-runner start_proxy that records TOKIO_WORKER_THREADS at call time."""
    seen: list[str | None] = []
    monkeypatch.setattr(runner, "is_supported", lambda: True)

    def _start(_config: Any) -> Any:
        seen.append(os.environ.get(_TOKIO))
        return fake_proxy()

    monkeypatch.setattr(runner, "start_proxy", _start)
    return seen


def _set_previous(monkeypatch: pytest.MonkeyPatch, previous: str | None) -> None:
    if previous is None:
        monkeypatch.delenv(_TOKIO, raising=False)
    else:
        monkeypatch.setenv(_TOKIO, previous)


def _record_env(monkeypatch: pytest.MonkeyPatch, seen: list[str | None]) -> None:
    """Wrap the current (intercepting) start_proxy to record TOKIO_WORKER_THREADS at call time."""
    inner = runner.start_proxy

    def _start(config: Any) -> Any:
        seen.append(os.environ.get(_TOKIO))
        return inner(config)

    monkeypatch.setattr(runner, "start_proxy", _start)


def test_plain_runner_starts_the_proxy_with_the_policy_worker_threads(
    monkeypatch: pytest.MonkeyPatch, plain_proxy_env: list[str | None]
) -> None:
    _set_previous(monkeypatch, None)
    r = AgentTurnRunner("gw.example", policy=ResolvedSandboxPolicy(proxy_worker_threads=7))
    r.close()
    assert plain_proxy_env == ["7"]


def test_plain_runner_without_a_policy_uses_the_default_worker_threads(
    monkeypatch: pytest.MonkeyPatch, plain_proxy_env: list[str | None]
) -> None:
    from centaur.config import DEFAULT_PROXY_WORKER_THREADS

    _set_previous(monkeypatch, None)
    r = AgentTurnRunner("gw.example", policy=None)
    r.close()
    assert plain_proxy_env == [str(DEFAULT_PROXY_WORKER_THREADS)]


@pytest.mark.parametrize("previous", [None, "32"])
def test_build_runner_starts_the_proxy_with_the_policy_worker_threads(
    state_dir: Path,
    intercepting: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    previous: str | None,
) -> None:
    _set_previous(monkeypatch, previous)
    seen: list[str | None] = []
    _record_env(monkeypatch, seen)
    r = AgentTurnRunner(
        "gw.example",
        policy=ResolvedSandboxPolicy(proxy_worker_threads=3),
        credential_routes=_credential_routes(),
        build_state_dir=state_dir,
    )
    try:
        assert intercepting["config"]["routes"]
        assert seen == ["3"]
        assert os.environ.get(_TOKIO) == previous
    finally:
        r.close()


def test_a_preset_worker_threads_value_is_overridden_then_restored(
    monkeypatch: pytest.MonkeyPatch, plain_proxy_env: list[str | None]
) -> None:
    _set_previous(monkeypatch, "32")
    r = AgentTurnRunner("gw.example", policy=ResolvedSandboxPolicy(proxy_worker_threads=5))
    try:
        assert plain_proxy_env == ["5"]
        assert os.environ.get(_TOKIO) == "32"
    finally:
        r.close()


def test_an_unset_worker_threads_variable_is_unset_again_after_start(
    monkeypatch: pytest.MonkeyPatch, plain_proxy_env: list[str | None]
) -> None:
    _set_previous(monkeypatch, None)
    r = AgentTurnRunner("gw.example", policy=ResolvedSandboxPolicy(proxy_worker_threads=2))
    try:
        assert plain_proxy_env == ["2"]
        assert _TOKIO not in os.environ
    finally:
        r.close()


@pytest.mark.parametrize("previous", [None, "32"])
def test_worker_threads_are_restored_when_the_plain_proxy_fails_to_start(
    monkeypatch: pytest.MonkeyPatch, previous: str | None
) -> None:
    _set_previous(monkeypatch, previous)
    seen: list[str | None] = []
    monkeypatch.setattr(runner, "is_supported", lambda: True)

    def _fail(_config: Any) -> Any:
        seen.append(os.environ.get(_TOKIO))
        raise RuntimeError("proxy failed")

    monkeypatch.setattr(runner, "start_proxy", _fail)
    with pytest.raises(RuntimeError, match="proxy failed"):
        AgentTurnRunner("gw.example", policy=ResolvedSandboxPolicy(proxy_worker_threads=6))
    assert seen == ["6"]
    assert os.environ.get(_TOKIO) == previous


@pytest.mark.parametrize("previous", [None, "32"])
def test_worker_threads_are_restored_when_the_build_proxy_fails_to_start(
    state_dir: Path,
    intercepting: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    previous: str | None,
) -> None:
    _set_previous(monkeypatch, previous)
    seen: list[str | None] = []

    def _fail(_config: Any) -> Any:
        seen.append(os.environ.get(_TOKIO))
        raise RuntimeError("proxy failed")

    monkeypatch.setattr(runner, "start_proxy", _fail)
    with pytest.raises(RuntimeError, match="proxy failed"):
        AgentTurnRunner(
            "gw.example",
            policy=ResolvedSandboxPolicy(proxy_worker_threads=6),
            credential_routes=_credential_routes(),
            build_state_dir=state_dir,
        )
    assert seen == ["6"]
    assert os.environ.get(_TOKIO) == previous


def test_a_missing_route_credential_fails_the_runner_without_naming_the_value(
    state_dir: Path, intercepting: dict[str, Any]
) -> None:
    intercepting["diagnostics"].append(
        {
            "code": "credential_not_found",
            "severity": "warning",
            "route_prefix": "centaur-maven-1",
            "message": "credential not found",
        }
    )
    with pytest.raises(runner.SandboxError) as excinfo:
        _route_runner(state_dir)
    message = str(excinfo.value)
    assert "repo.example.com/repository/public" in message
    assert _MVN_VALUE not in message and _NPM_VALUE not in message
    assert not any((state_dir / "proxy").iterdir())
    assert not any(key.exists() for key in intercepting["keys"])


def test_java_turn_without_routes_gets_a_truststore_from_the_host_bundle(
    tmp_path: Path,
    state_dir: Path,
    repo_deps: Path,
    state_scratch: Path,
    intercepting: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_root = "-----BEGIN CERTIFICATE-----\nMIIBcorporateroot\n-----END CERTIFICATE-----\n"
    host_bundle = (tmp_path / "host-ca.pem").resolve()
    host_bundle.write_text(host_root)
    profile = runner.HostProfile(os_name="test", ca_bundle=host_bundle)
    monkeypatch.setattr(runner, "host_profile", lambda: profile)
    monkeypatch.setattr(buildenv, "host_profile", lambda: profile)
    jdk, imported = _fake_keytool(tmp_path, monkeypatch)
    r = AgentTurnRunner("gw.example", build_state_dir=state_dir)
    try:
        r.run(
            _turn(deps_root=repo_deps, java_home=jdk, maven_build=True),
            {"stage": "implement"},
            scratch=state_scratch,
        )
    finally:
        r.close()
    assert intercepting["config"]["routes"] == []
    assert any("MIIBcorporateroot" in pem for pem in imported)
    shell_env = json.loads(intercepting["files"]["input.json"])["_shell_env"]
    opts = shell_env["JAVA_TOOL_OPTIONS"].split()
    p12 = Path(
        next(o for o in opts if o.startswith("-Djavax.net.ssl.trustStore=")).split("=", 1)[1]
    )
    assert f"-Djavax.net.ssl.trustStore={p12}" in shell_env["MAVEN_ARGS"]
    grants = intercepting["grants"]
    assert any(_under(p12, g) for g, m in grants if m == runner.AccessMode.READ)
    assert not any(_under(p12, g) for g, m in grants if m == runner.AccessMode.READ_WRITE)
    assert not _under(p12, str(state_dir / "__deps__"))
    # The shell CA env is the host default, as without a build runner.
    assert shell_env["SSL_CERT_FILE"] == str(host_bundle)
    assert shell_env["REQUESTS_CA_BUNDLE"] == str(host_bundle)
    assert "NODE_EXTRA_CA_CERTS" not in shell_env


def test_build_turn_trusts_the_intercept_ca_through_a_read_only_bundle(
    state_dir: Path, repo_deps: Path, state_scratch: Path, intercepting: dict[str, Any]
) -> None:
    r = _route_runner(state_dir)
    try:
        r.run(_turn(deps_root=repo_deps), {"stage": "implement"}, scratch=state_scratch)
    finally:
        r.close()
    env = intercepting["env"]
    job = json.loads(intercepting["files"]["input.json"])
    shell_env = job["_shell_env"]
    bundle = Path(shell_env["SSL_CERT_FILE"])
    for var in _ALL_CA_VARS:
        assert shell_env[var] == str(bundle), var
        assert env[var] == str(bundle), var
    assert shell_env["PIP_USE_DEPRECATED"] == "legacy-certs"
    grants = intercepting["grants"]
    read = [g for g, m in grants if m == runner.AccessMode.READ]
    written = [g for g, m in grants if m == runner.AccessMode.READ_WRITE]
    assert any(_under(bundle, g) for g in read)
    assert not any(_under(bundle, g) for g in written)
    assert not _under(bundle, str(state_dir / "__deps__"))


def test_build_turn_bundle_holds_system_roots_and_the_current_intercept_ca(
    state_dir: Path, repo_deps: Path, state_scratch: Path, intercepting: dict[str, Any]
) -> None:
    r = _route_runner(state_dir)
    try:
        r.run(_turn(deps_root=repo_deps), {"stage": "implement"}, scratch=state_scratch)
        bundle = Path(
            json.loads(intercepting["files"]["input.json"])["_shell_env"]["SSL_CERT_FILE"]
        )
        body = bundle.read_text()
        assert _SYSTEM_ROOT in body
        assert intercepting["ca"] in body
    finally:
        r.close()


def _fake_keytool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[str]]:
    from centaur.sandbox.buildenv import java

    jdk = (tmp_path / "jdk").resolve()
    (jdk / "bin").mkdir(parents=True)
    (jdk / "bin" / "keytool").write_text("#!/bin/sh\n")
    (jdk / "bin" / "keytool").chmod(0o755)
    imported: list[str] = []

    def _run(cmd: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        cmd = [str(c) for c in cmd]
        imported.append(str(k.get("input", "")))
        store = Path(cmd[cmd.index("-keystore") + 1])
        with store.open("ab") as fh:
            fh.write(b"cert")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(java.subprocess, "run", _run)
    monkeypatch.setattr(java.shutil, "which", lambda _n: None)
    return jdk, imported


def test_java_turn_truststore_holds_the_intercept_ca_and_is_granted_read_only(
    tmp_path: Path,
    state_dir: Path,
    repo_deps: Path,
    state_scratch: Path,
    intercepting: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jdk, imported = _fake_keytool(tmp_path, monkeypatch)
    r = _route_runner(state_dir)
    try:
        r.run(
            _turn(deps_root=repo_deps, java_home=jdk, maven_build=True),
            {"stage": "implement"},
            scratch=state_scratch,
        )
    finally:
        r.close()
    assert any("MIIBsystemroot" in pem for pem in imported)
    assert any("MIIBintercept1" in pem for pem in imported)
    shell_env = json.loads(intercepting["files"]["input.json"])["_shell_env"]
    opts = shell_env["JAVA_TOOL_OPTIONS"].split()
    p12 = Path(
        next(o for o in opts if o.startswith("-Djavax.net.ssl.trustStore=")).split("=", 1)[1]
    )
    assert f"-Djavax.net.ssl.trustStore={p12}" in shell_env["MAVEN_ARGS"]
    grants = intercepting["grants"]
    assert any(_under(p12, g) for g, m in grants if m == runner.AccessMode.READ)
    assert not any(_under(p12, g) for g, m in grants if m == runner.AccessMode.READ_WRITE)
    assert not _under(p12, str(state_dir / "__deps__"))


def test_a_new_intercept_ca_gets_a_new_truststore(
    tmp_path: Path,
    state_dir: Path,
    repo_deps: Path,
    state_scratch: Path,
    intercepting: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jdk, imported = _fake_keytool(tmp_path, monkeypatch)
    turn = _turn(deps_root=repo_deps, java_home=jdk, maven_build=True)
    stores: list[str] = []
    for _ in range(2):
        r = _route_runner(state_dir)
        try:
            r.run(turn, {"stage": "implement"}, scratch=state_scratch)
            stores.append(
                json.loads(intercepting["files"]["input.json"])["_shell_env"]["JAVA_TOOL_OPTIONS"]
            )
        finally:
            r.close()
    assert any("MIIBintercept2" in pem for pem in imported)
    assert stores[0] != stores[1]


@pytest.mark.parametrize("routes_enabled", [True, False])
def test_no_credential_value_reaches_payload_env_or_scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state_dir: Path,
    repo_deps: Path,
    state_scratch: Path,
    maven_worktree: Path,
    host_settings: Any,
    intercepting: dict[str, Any],
    routes_enabled: bool,
) -> None:
    # Keep both variants independent of the local JDK and host CA bundle.
    monkeypatch.setattr(runner, "ensure_jdk_truststore", lambda *args: None)
    npmrc = tmp_path / "host.npmrc"
    npmrc.write_text(f"//reg.example/npm/group/:_authToken={_NPM_VALUE}\nkey=KEY-SECRET\n")
    pipconf = tmp_path / "host-pip.conf"
    pipconf.write_text(
        "[global]\nindex-url = https://u:pip-ROUTE-SECRET@nx.example/pypi/simple\n"
        "proxy = https://u:PROXY-SECRET@forward.example/\n"
        "extra_index_url = https://u:OTHER-SECRET@nx.example/extra/\n"
    )
    host_maven = host_settings.write(tmp_path / "home")
    host_maven.write_text(
        host_settings.xml.replace(
            "https://repo.example.com/", "https://u:MIRROR-SECRET@repo.example.com/"
        )
    )
    wt = maven_worktree
    turn = _turn(
        read_roots=(wt,),
        write_roots=(wt,),
        target_worktree=wt,
        deps_root=repo_deps,
        maven_build=True,
        host_maven_settings=host_maven,
        host_configs=(("npm", npmrc), ("pip", pipconf)),
        package_indexes=PackageIndexes(
            npm_registry="https://u:URL-SECRET@reg.example/npm/group/",
            go_proxy="https://u:GO-SECRET@reg.example/go/",
        ),
    )
    r = (
        _route_runner(state_dir)
        if routes_enabled
        else AgentTurnRunner("gw.example", build_state_dir=state_dir)
    )
    try:
        r.run(turn, {"stage": "implement"}, scratch=state_scratch)
    finally:
        r.close()
    secrets = (
        _NPM_VALUE,
        _MVN_VALUE,
        "mvn-ROUTE-SECRET",
        "pip-ROUTE-SECRET",
        "KEY-SECRET",
        "PROXY-SECRET",
        "OTHER-SECRET",
        "MIRROR-SECRET",
        "URL-SECRET",
        "GO-SECRET",
        host_settings.password,
    )
    assert intercepting["env"]["npm_config_registry"] == "https://reg.example/npm/group/"
    shell_env = json.loads(intercepting["files"]["input.json"])["_shell_env"]
    for env in (intercepting["env"], shell_env):
        assert env["COREPACK_NPM_REGISTRY"] == "https://reg.example/npm/group"
        assert env["GOPROXY"] == "https://reg.example/go/"
    left = {p.name: p.read_text() for p in state_scratch.rglob("*") if p.is_file()}
    for secret in secrets:
        assert not any(secret in body for body in intercepting["files"].values()), secret
        assert not any(secret in body for body in left.values()), secret
        assert not any(secret in v for v in intercepting["env"].values()), secret


# ---------------------------------------------------------------------------------------
# _build_capabilities: per-repo deps roots are disjoint
# ---------------------------------------------------------------------------------------


def test_build_capabilities_grants_only_this_repos_deps_root(
    tmp_path: Path, scratch: Path, fake_proxy: Any, recorded_caps: None
) -> None:
    deps = (tmp_path / "__deps__").resolve()
    a, b = deps / "acme__a", deps / "acme__b"
    a.mkdir(parents=True)
    b.mkdir()
    caps = runner._build_capabilities(_turn(deps_root=a), scratch, fake_proxy())
    written = [p for p, m in caps.paths if m == runner.AccessMode.READ_WRITE]  # type: ignore[attr-defined]
    assert str(a) in written
    assert not any(_under(b, g) for g in written)
    assert str(deps) not in written


# ---------------------------------------------------------------------------------------
# Private per-turn git index and turn process cleanup
# ---------------------------------------------------------------------------------------


def test_turn_shell_env_points_git_at_the_private_index_copy(
    scratch: Path, fake_exec: dict[str, Any]
) -> None:
    index = scratch / "git-index"
    index.write_bytes(b"DIRC")
    r = AgentTurnRunner("gw.example")
    try:
        r.run(_turn(git_index_file=index), {"stage": "implement"}, scratch=scratch)
    finally:
        r.close()
    job = json.loads(fake_exec["files"]["input.json"][0])
    assert job["_shell_env"]["GIT_INDEX_FILE"] == str(index)
    assert fake_exec["env"]["GIT_INDEX_FILE"] == str(index)


def test_a_turn_without_a_private_index_leaves_git_index_file_unset(
    scratch: Path, fake_exec: dict[str, Any]
) -> None:
    r = AgentTurnRunner("gw.example")
    try:
        r.run(_turn(), {"stage": "plan"}, scratch=scratch)
    finally:
        r.close()
    job = json.loads(fake_exec["files"]["input.json"][0])
    assert "GIT_INDEX_FILE" not in job["_shell_env"]
    assert "GIT_INDEX_FILE" not in fake_exec["env"]


def test_the_parent_token_never_reaches_the_turn_env_or_payload(
    scratch: Path, fake_exec: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The Linux reaper spares processes carrying this token; a turn must never inherit it.
    monkeypatch.setenv("CENTAUR_PARENT_TOKEN", "parent-secret-token")
    r = AgentTurnRunner("gw.example")
    try:
        r.run(_turn(), {"stage": "implement"}, scratch=scratch)
    finally:
        r.close()
    assert "parent-secret-token" not in fake_exec["files"]["input.json"][0]
    assert "parent-secret-token" not in json.dumps(fake_exec["env"])


def test_build_capabilities_grants_a_read_root_read_only_beside_a_writable_worktree(
    tmp_path: Path, scratch: Path, fake_proxy: Any, recorded_caps: None
) -> None:
    # The session git dir rides as a read root: the turn can read history, never write it.
    wt = (tmp_path / "wt").resolve()
    git_dir = (tmp_path / "state" / "gitdirs" / "repo" / "task-1").resolve()
    wt.mkdir()
    git_dir.mkdir(parents=True)
    caps = runner._build_capabilities(
        _turn(read_roots=(wt, git_dir), write_roots=(wt,), target_worktree=wt),
        scratch,
        fake_proxy(),
    )
    grants: dict[str, set[Any]] = {}
    for path, mode in caps.paths:  # type: ignore[attr-defined]
        grants.setdefault(path, set()).add(mode)
    assert grants[str(git_dir)] == {runner.AccessMode.READ}
    assert runner.AccessMode.READ_WRITE in grants[str(wt)]


def _write_pid_atomically(target: Path, pid: int) -> None:
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(str(pid))
    os.replace(tmp, target)


def _gone(pid: int, timeout: float = 5.0) -> bool:
    """Whether ``pid`` no longer runs (absent, or a zombie awaiting its reaper)."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        if not state or state.startswith("Z"):
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def leader_exec(monkeypatch: pytest.MonkeyPatch, fake_proxy: Any, tmp_path: Path) -> dict[str, Any]:
    """A fake ``sandboxed_exec`` whose 'child' is a real process-group leader.

    The leader stands in for the turn's entrypoint: it writes its pid to ``CENTAUR_TURN_PID``
    first, then backgrounds a writer in its own group and exits, as an agent's shell would.
    ``seen["rewrite"]``, when set, is a pid the 'child' writes over the pid file afterwards.
    """
    import sys
    import time

    seen: dict[str, Any] = {"rewrite": None}
    monkeypatch.setattr(runner, "is_supported", lambda: True)
    monkeypatch.setattr(runner, "start_proxy", lambda _config: fake_proxy())
    monkeypatch.setattr(runner, "_build_capabilities", lambda *a, **k: None)
    bg_pid_file = tmp_path / "bg.pid"

    def _exec(caps: Any, argv: list[str], **kw: Any) -> _ExecResult:
        pid_file = Path(dict(kw["env"])["CENTAUR_TURN_PID"])
        script = (
            "import os, subprocess, sys, time\n"
            "pid_file, bg_file = sys.argv[1], sys.argv[2]\n"
            "tmp = pid_file + '.tmp'\n"
            "open(tmp, 'w').write(str(os.getpid()))\n"
            "os.replace(tmp, pid_file)\n"
            "bg = subprocess.Popen(['sleep', '300'], stdin=subprocess.DEVNULL,\n"
            "    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "open(bg_file, 'w').write(str(bg.pid))\n"
            "time.sleep(300)\n"
        )
        leader = subprocess.Popen(
            [sys.executable, "-c", script, str(pid_file), str(bg_pid_file)],
            start_new_session=True,
        )
        seen["leader"] = leader
        deadline = time.monotonic() + 10
        while not bg_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        seen["bg"] = int(bg_pid_file.read_text())
        # Give the parent's watcher time to take the first value before any rewrite.
        time.sleep(1.0)
        if seen["rewrite"] is not None:
            _write_pid_atomically(pid_file, seen["rewrite"])
            time.sleep(0.5)
        # The direct child 'exits' (nono returns) while the leader and its writer keep running.
        return _ExecResult()

    monkeypatch.setattr(runner, "sandboxed_exec", _exec)
    return seen


def _cleanup(*pids: int) -> None:
    import signal

    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_run_kills_the_turns_process_group_including_backgrounded_work(
    scratch: Path, leader_exec: dict[str, Any]
) -> None:
    r = AgentTurnRunner("gw.example")
    try:
        r.run(_turn(), {"stage": "implement"}, scratch=scratch)
    finally:
        r.close()
    leader = leader_exec["leader"]
    try:
        assert leader.wait(timeout=5) is not None
        assert _gone(leader_exec["bg"]), "a backgrounded turn process outlived the turn"
    finally:
        _cleanup(leader.pid, leader_exec["bg"])


def test_a_rewritten_pid_file_cannot_redirect_the_group_kill(
    scratch: Path, leader_exec: dict[str, Any]
) -> None:
    import sys

    # A decoy in its own group (another session leader the operator owns): a turn that rewrites
    # the pid file after its entrypoint's first write must not get it killed.
    decoy = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(300)"], start_new_session=True
    )
    leader_exec["rewrite"] = decoy.pid
    r = AgentTurnRunner("gw.example")
    try:
        r.run(_turn(), {"stage": "implement"}, scratch=scratch)
        assert decoy.poll() is None, "the decoy named by a later pid-file write was killed"
        # The real turn group (from the first write) was still killed.
        assert leader_exec["leader"].wait(timeout=5) is not None
    finally:
        r.close()
        _cleanup(decoy.pid)
        if "leader" in leader_exec:
            _cleanup(leader_exec["leader"].pid, leader_exec["bg"])
        decoy.wait(timeout=5)


def test_a_pid_naming_the_parents_own_group_is_never_killed(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, fake_proxy: Any
) -> None:
    # The child names the parent's own pid: the watcher refuses it (not a separate group leader),
    # so the parent survives to run this assertion at all.
    monkeypatch.setattr(runner, "is_supported", lambda: True)
    monkeypatch.setattr(runner, "start_proxy", lambda _config: fake_proxy())
    monkeypatch.setattr(runner, "_build_capabilities", lambda *a, **k: None)
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(runner.os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))

    def _exec(caps: Any, argv: list[str], **kw: Any) -> _ExecResult:
        import time

        _write_pid_atomically(Path(dict(kw["env"])["CENTAUR_TURN_PID"]), os.getpid())
        time.sleep(1.0)
        return _ExecResult()

    monkeypatch.setattr(runner, "sandboxed_exec", _exec)
    r = AgentTurnRunner("gw.example")
    try:
        r.run(_turn(), {"stage": "implement"}, scratch=scratch)
    finally:
        r.close()
    assert os.getpgrp() not in [pgid for pgid, _sig in killed]


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="Linux subreaper")
def test_linux_reaper_kills_an_escaped_child_without_the_parent_token(tmp_path: Path) -> None:
    # Run in a separate interpreter so pytest itself never becomes a child subreaper.
    import sys

    script = r"""
import json, os, subprocess, sys, time
from centaur.sandbox.host import host_profile

reaper = host_profile().process_reaper
assert reaper is not None
reaper.enable()
token = os.environ["CENTAUR_PARENT_TOKEN"]

def escape(env):
    # Double fork via sh + setsid: the sleeper leaves our group and is orphaned to us.
    out = subprocess.run(
        ["sh", "-c", "setsid sleep 300 >/dev/null 2>&1 </dev/null & echo $!"],
        env=env, capture_output=True, text=True, check=True,
    )
    return int(out.stdout.strip())

bare_env = {k: v for k, v in os.environ.items() if k != "CENTAUR_PARENT_TOKEN"}
escaper = escape(bare_env)
helper = escape(dict(os.environ))
time.sleep(0.3)

def ppid(pid):
    try:
        return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
    except FileNotFoundError:
        return None

orphaned_to_us = ppid(escaper) == os.getpid()
reaper.reap()
time.sleep(0.2)
result = {
    "orphaned_to_us": orphaned_to_us,
    "escaper_gone": not os.path.exists(f"/proc/{escaper}"),
    "helper_alive": os.path.exists(f"/proc/{helper}"),
}
os.kill(helper, 9)
print(json.dumps(result))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["orphaned_to_us"] is True
    # Killed and reaped: no zombie left behind under the subreaper.
    assert result["escaper_gone"] is True
    # The parent's own detached helper (carrying the token) survives.
    assert result["helper_alive"] is True
