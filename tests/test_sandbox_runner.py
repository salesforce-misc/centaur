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
from pathlib import Path
from typing import Any

import pytest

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
    from centaur.sandbox import _host
    from centaur.sandbox.buildenv import hostconfig, maven

    assert runner._PROXY_ROUTING_VARS is buildenv._PROXY_ROUTING_VARS
    assert runner.resolve_shell_env is buildenv.resolve_shell_env
    assert runner._stage_maven_settings is maven._stage_maven_settings
    assert runner._stage_host_configs is hostconfig._stage_host_configs
    assert runner._system_ca_bundle is _host._system_ca_bundle
    assert runner._developer_dir is _host._developer_dir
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


def test_run_stages_maven_settings_and_keeps_secrets_out_of_shell_env(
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

    # The merged settings.xml is in scratch (0600), carries the proxy token, and (new posture)
    # carries the host artifact-repository password resolved to plaintext in the staged file.
    settings_body, settings_mode = fake_exec["files"]["settings.xml"]
    assert settings_mode == 0o600
    assert fake_proxy.token in settings_body
    assert host_settings.password in settings_body

    # input.json's _shell_env holds NEITHER secret (the credential lives only in the scratch file,
    # never in the payload or a shell env value), and points Maven at the scratch settings.
    job = json.loads(fake_exec["files"]["input.json"][0])
    shell_env = job["_shell_env"]
    assert fake_proxy.token not in json.dumps(job)
    assert host_settings.password not in json.dumps(job)
    assert f"-s {scratch / 'settings.xml'}" in shell_env["MAVEN_ARGS"]
    assert f"-Dmaven.repo.local={deps_root / 'm2'}" in shell_env["MAVEN_ARGS"]

    # The process env carries the SAME shell-safe values as the payload (one source, no drift).
    proc_env = fake_exec["env"]
    for key, value in shell_env.items():
        assert proc_env[key] == value, key
    # Neither secret reaches ANY shell-safe or build env var (only the scratch file / confined set).
    for var in ("MAVEN_ARGS", "JAVA_TOOL_OPTIONS"):
        assert fake_proxy.token not in proc_env.get(var, "")
    assert not any(host_settings.password in v for v in proc_env.values())

    # A direct resolve_shell_env call carries neither secret either.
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


def test_run_stages_host_npm_and_pip_config_copies(
    tmp_path: Path, deps_root: Path, scratch: Path, fake_exec: dict[str, Any]
) -> None:
    npmrc = tmp_path / "host.npmrc"
    npmrc.write_text("//registry.example/:_authToken=npm-SECRET\n")
    pipconf = tmp_path / "host-pip.conf"
    pipconf.write_text("[global]\nindex-url = https://pypi.org/simple\n")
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
    assert files["npmrc"] == (npmrc.read_text(), 0o600)
    assert files["pip.conf"] == (pipconf.read_text(), 0o600)
    env = fake_exec["env"]
    assert env["NPM_CONFIG_USERCONFIG"] == str(scratch / "npmrc")
    assert env["PIP_CONFIG_FILE"] == str(scratch / "pip.conf")
    assert "PIP_INDEX_URL" not in env  # the staged pip.conf owns pip's index
    job = json.loads(files["input.json"][0])
    assert job["_shell_env"]["NPM_CONFIG_USERCONFIG"] == str(scratch / "npmrc")
    # npm's default registry is the configured one; the staged .npmrc only adds auth/scopes.
    assert env["npm_config_registry"] == MIRROR_NPM
    assert job["_shell_env"]["npm_config_registry"] == MIRROR_NPM
    # The copied credential lives only in the scratch file, not the payload.
    assert "npm-SECRET" not in json.dumps(job)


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
