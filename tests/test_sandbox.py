"""Integration tests for the nono whole-agent sandbox runner.

These run a real ``sandboxed_exec`` child, so they are skipped where nono is unsupported. They use a
tiny in-package child module (``centaur.sandbox._probe``) rather than the planner, to test
confinement without the gateway. The tests that start a real sandbox also take ``real_sandbox``,
which skips them when a session-scoped probe cannot start one (a nested sandbox: nono cannot start
a sandbox from inside another), so they behave the same under any sandboxing harness.
"""

from __future__ import annotations

import socket
import threading
from pathlib import Path
from urllib.parse import urlsplit

import nono_py
import pytest

from centaur.config import ResolvedSandboxPolicy
from centaur.sandbox import AgentTurn, SandboxError
from centaur.sandbox.host import host_profile
from centaur.sandbox.runner import AgentTurnRunner

pytestmark = pytest.mark.skipif(not nono_py.is_supported(), reason="nono sandbox unsupported here")

PROBE = "centaur.sandbox._probe"


@pytest.fixture(scope="session")
def _sandbox_can_start() -> bool:
    """Whether a trivial nono sandbox (``/usr/bin/true``) can start here; probed once, lazily."""
    caps = nono_py.CapabilitySet()
    for root in ("/usr", "/bin", "/System", "/Library", "/private/var/db/dyld"):
        if Path(root).is_dir():
            caps.allow_path(root, nono_py.AccessMode.READ)
    try:
        result = nono_py.sandboxed_exec(caps, ["/usr/bin/true"], timeout_secs=10, inherit_env=False)
    except (RuntimeError, ValueError, OSError):
        return False
    return bool(result.exit_code == 0)


@pytest.fixture
def real_sandbox(_sandbox_can_start: bool) -> None:
    if not _sandbox_can_start:
        pytest.skip("nested sandbox: a nono sandbox cannot be started from inside another sandbox")


def _runner() -> AgentTurnRunner:
    # No gateway traffic in these tests, but the runner requires a host to pin the proxy.
    return AgentTurnRunner("example.com")


def test_runner_accepts_multiple_allowed_hosts() -> None:
    # Several model provider hosts are all pinned; construction must succeed.
    runner = AgentTurnRunner("api.anthropic.com", "api.openai.com")
    runner.close()


def test_runner_allows_all_egress_without_explicit_hosts() -> None:
    # The policy escape hatch opens egress entirely; no explicit host is required to start.
    runner = AgentTurnRunner(policy=ResolvedSandboxPolicy(allow_all_egress=True))
    try:
        assert runner.policy.allow_all_egress is True
    finally:
        runner.close()


def test_runner_requires_a_host_when_egress_is_not_open() -> None:
    # Tight default with no derived host and no egress_allow cannot pin the proxy.
    with pytest.raises(SandboxError, match="at least one allowed host"):
        AgentTurnRunner(policy=ResolvedSandboxPolicy())


def test_runner_stores_loopback_ports_from_policy() -> None:
    policy = ResolvedSandboxPolicy(egress_allow=("pypi.org",), loopback_ports=(0, 6379))
    runner = AgentTurnRunner("gateway.example", policy=policy)
    try:
        assert runner._loopback_ports == (0, 6379)
    finally:
        runner.close()


def test_build_capabilities_grants_configured_loopback_ports(tmp_path: Path) -> None:
    # Regression for the loopback blocker: configured ports get an explicit loopback
    # grant on top of proxy-only egress (which otherwise blocks every non-proxy socket).
    from unittest.mock import patch

    from centaur.sandbox import runner as runner_mod

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    r = AgentTurnRunner("example.com", policy=ResolvedSandboxPolicy(loopback_ports=(0, 6379, 5432)))
    try:
        with patch.object(
            runner_mod.CapabilitySet, "allow_localhost_port", autospec=True
        ) as granted:
            runner_mod._build_capabilities(_turn(), scratch, r._proxy, r._loopback_ports)
        granted_ports = [call.args[0] for call in granted.call_args_list]
    finally:
        r.close()
    assert granted_ports == [0, 6379, 5432]


def _turn(**kw: object) -> AgentTurn:
    base: dict[str, object] = {
        "module": PROBE,
        "model_api_key": "unused",
    }
    base.update(kw)
    return AgentTurn(**base)  # type: ignore[arg-type]


def test_child_can_write_only_into_write_roots(tmp_path: Path, real_sandbox: None) -> None:
    ro = tmp_path / "ro"
    rw = tmp_path / "rw"
    ro.mkdir()
    rw.mkdir()
    (ro / "data.txt").write_text("secret-but-readable")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    runner = _runner()
    try:
        result = runner.run(
            _turn(read_roots=(ro,), write_roots=(rw,)),
            {
                "read": str(ro / "data.txt"),
                "write": str(rw / "out.txt"),
                "deny_write": str(ro / "x"),
            },
            scratch=scratch,
        )
    finally:
        runner.close()

    assert result.ok, result.stderr
    assert result.result is not None
    assert result.result["read_ok"] is True
    assert result.result["write_ok"] is True
    # Writing into a read-only root is denied by the kernel sandbox.
    assert result.result["deny_write_blocked"] is True
    assert (rw / "out.txt").read_text() == "written-by-child"


def test_child_cannot_read_outside_any_root(tmp_path: Path, real_sandbox: None) -> None:
    secret = tmp_path / "secret"
    rw = tmp_path / "rw"
    secret.mkdir()
    rw.mkdir()
    (secret / "s.txt").write_text("classified")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    runner = _runner()
    try:
        result = runner.run(
            _turn(write_roots=(rw,)),
            {"deny_read": str(secret / "s.txt")},
            scratch=scratch,
        )
    finally:
        runner.close()

    assert result.ok, result.stderr
    assert result.result is not None
    assert result.result["deny_read_blocked"] is True


def test_missing_read_root_raises(tmp_path: Path) -> None:
    runner = _runner()
    try:
        with pytest.raises(SandboxError, match="read root does not exist"):
            runner.run(
                _turn(read_roots=(tmp_path / "nope",)),
                {},
                scratch=tmp_path,
            )
    finally:
        runner.close()


def test_capabilities_cover_ca_bundle_dir_and_zoneinfo(tmp_path: Path, real_sandbox: None) -> None:
    # Regression for the "struggling to set up the virtualenv" trace: uv/curl must be able to follow
    # /etc/ssl/cert.pem (often a symlink, e.g. to a corporate CA bundle) and resolve timezones. The
    # builder grants the resolved CA bundle's DIRECTORY and the zoneinfo symlink target.
    from centaur.sandbox import runner as runner_mod

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    r = _runner()
    try:
        caps = runner_mod._build_capabilities(_turn(), scratch, r._proxy)
    finally:
        r.close()
    ca = runner_mod.host_profile().ca_bundle
    if ca is not None:
        assert caps.path_covered(str(ca)), "resolved CA bundle must be readable"
        assert caps.path_covered(str(ca.parent)), "CA bundle dir must be readable (follow symlink)"
    # zoneinfo lives under /usr/share/zoneinfo (a symlink on macOS whose target resolves under
    # /private/var/db/timezone; a real dir on Linux). Assert the RESOLVED path is covered.
    zoneinfo_utc = Path("/usr/share/zoneinfo/UTC")
    if zoneinfo_utc.exists():
        assert caps.path_covered(str(zoneinfo_utc.resolve()))


def test_resolve_shell_env_preserves_authenticated_local_proxy_urls(tmp_path: Path) -> None:
    from centaur.sandbox import runner as runner_mod

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    r = _runner()
    try:
        shell_env = runner_mod.resolve_shell_env(scratch, r._proxy)
        token = dict(r._proxy.sandbox_env())["NONO_PROXY_TOKEN"]
    finally:
        r.close()
    assert shell_env["TMPDIR"] == str(scratch)
    # Build tools authenticate to the local proxy via its URLs.
    assert token
    for key in ("HTTP_PROXY", "HTTPS_PROXY"):
        assert urlsplit(shell_env[key]).password == token
    assert "NONO_PROXY_TOKEN" not in shell_env
    ca = runner_mod.host_profile().ca_bundle
    if ca is not None:
        assert shell_env["SSL_CERT_FILE"] == str(ca)


def test_child_env_splits_shell_safe_and_confined(tmp_path: Path) -> None:
    # The model key and child wiring stay out of the build environment.
    from centaur.sandbox import runner as runner_mod

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    r = _runner()
    try:
        turn = _turn(model_api_key="MODEL-KEY-SECRET", model_base_url="https://gw.example/v1")
        proc_env = dict(runner_mod._child_env(turn, scratch, r._proxy))
        shell_env = runner_mod.resolve_shell_env(scratch, r._proxy)
    finally:
        r.close()
    # Process env carries both the secret (model key + endpoint) and the shell-safe routing/TMPDIR.
    assert proc_env["CENTAUR_MODEL_KEY"] == "MODEL-KEY-SECRET"
    assert proc_env["CENTAUR_MODEL_BASE_URL"] == "https://gw.example/v1"
    assert proc_env["TMPDIR"] == str(scratch)
    # The shell omits the standalone proxy token variable and process-specific fields.
    assert "CENTAUR_MODEL_KEY" not in shell_env
    assert "CENTAUR_MODEL_BASE_URL" not in shell_env
    assert "MODEL-KEY-SECRET" not in shell_env.values()
    assert "CENTAUR_TURN_INPUT" not in shell_env
    assert "NONO_PROXY_TOKEN" not in shell_env


def test_confined_env_exports_model_key_and_base_url_only_when_set(tmp_path: Path) -> None:
    from centaur.sandbox import runner as runner_mod

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    r = _runner()
    try:
        native = runner_mod._confined_env(_turn(model_api_key="sk-native"), scratch, r._proxy)
        gateway = runner_mod._confined_env(
            _turn(model_api_key="sk-gw", model_base_url="https://gw.example/v1"), scratch, r._proxy
        )
    finally:
        r.close()
    assert native["CENTAUR_MODEL_KEY"] == "sk-native"
    assert "CENTAUR_MODEL_BASE_URL" not in native
    assert gateway["CENTAUR_MODEL_KEY"] == "sk-gw"
    assert gateway["CENTAUR_MODEL_BASE_URL"] == "https://gw.example/v1"


def _loopback_listener() -> tuple[socket.socket, int]:
    """A parent-held loopback listener (stands in for a docker-published service on loopback)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)

    def _serve() -> None:
        while True:
            try:
                conn, _ = srv.accept()
                conn.sendall(b"ok")
                conn.close()
            except OSError:
                return

    threading.Thread(target=_serve, daemon=True).start()
    return srv, srv.getsockname()[1]


def test_child_connects_to_parent_loopback_service_only_when_port_allow_listed(
    tmp_path: Path, real_sandbox: None
) -> None:
    """The parent-managed-service pattern: host runs a service on loopback (e.g. docker-published
    Postgres on 127.0.0.1:5432); the sandboxed child reaches it ONLY when the port is in
    ``loopback_ports`` (otherwise ``proxy_only`` blocks the socket). This is the designed path for
    stateful-service tests — docker stays on the trusted host; only a loopback connection crosses.
    """
    srv, port = _loopback_listener()
    scratch_a = tmp_path / "a"
    scratch_b = tmp_path / "b"
    scratch_a.mkdir()
    scratch_b.mkdir()
    try:
        # Not allow-listed: proxy_only blocks the connect.
        blocked = AgentTurnRunner("example.com", policy=ResolvedSandboxPolicy())
        try:
            res = blocked.run(
                _turn(), {"connect": {"host": "127.0.0.1", "port": port}}, scratch=scratch_a
            )
        finally:
            blocked.close()
        assert res.ok, res.stderr
        assert res.result is not None
        assert res.result["connect_ok"] is False

        # Allow-listed: the loopback grant punches through for exactly this port.
        granted = AgentTurnRunner(
            "example.com", policy=ResolvedSandboxPolicy(loopback_ports=(port,))
        )
        try:
            res2 = granted.run(
                _turn(), {"connect": {"host": "127.0.0.1", "port": port}}, scratch=scratch_b
            )
        finally:
            granted.close()
        assert res2.ok, res2.stderr
        assert res2.result is not None
        assert res2.result["connect_ok"] is True
    finally:
        srv.close()


def test_host_profile_lets_the_agent_stack_and_build_tools_run(
    tmp_path: Path, real_sandbox: None
) -> None:
    # End to end on whatever host runs the suite: the child imports the agent stack (which reads
    # host files at import time, such as /etc/mime.types on Linux) and runs the commands a build
    # turn relies on, with the shell env and grants the host profile produced.
    import shutil
    import subprocess

    work = (tmp_path / "work").resolve()
    work.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    (work / "README.md").write_text("hello\n")
    subprocess.run(["git", "-C", str(work), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(work), "commit", "-qm", "init"], check=True)
    deps = tmp_path / "deps"
    deps.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    commands = {
        "sh": ["sh", "-c", "echo ok"],
        "cat": ["cat", "README.md"],
        "sed": ["sed", "-n", "1p", "README.md"],
        "grep": ["grep", "-c", "hello", "README.md"],
        "find": ["find", ".", "-maxdepth", "1", "-name", "README.md"],
        # macOS mktemp prefers the per-user _CS_DARWIN_USER_TEMP_DIR (an ungranted
        # /var/folders dir) over $TMPDIR, so name the scratch dir explicitly. GNU and BSD both
        # honour -p.
        "mktemp": ["sh", "-c", 'mktemp -p "$TMPDIR"'],
        "git_status": ["git", "status", "--short"],
        "git_log": ["git", "log", "--oneline", "-1"],
    }
    if shutil.which("uv"):
        commands["uv"] = ["uv", "--version"]
    if "go" in host_profile().providers:
        # The driver alone can report its version without a usable compiler or standard library.
        # Compile a small library without linking the full runtime under the probe's 8 MiB cap.
        (work / "bits.go").write_text(
            'package example\nimport "math/bits"\n'
            "func Count(v uint) int { return bits.OnesCount(v) }\n"
        )
        commands["go"] = ["go", "build", "-o", "bits.a", "bits.go"]

    runner = _runner()
    try:
        result = runner.run(
            _turn(write_roots=(work,), deps_root=deps, timeout_seconds=120),
            {"smoke": {"cwd": str(work), "commands": commands}},
            scratch=scratch,
        )
    finally:
        runner.close()

    assert result.ok, result.stderr
    assert result.result is not None
    smoke = result.result["smoke"]
    assert smoke["import"] == "ok"
    ran = smoke["commands"]
    failed = {name: r for name, r in ran.items() if r["rc"] != 0}
    assert failed == {}
    assert ran["cat"]["out"] == "hello"
    assert ran["git_log"]["out"].endswith(" init")
    if "go" in commands:
        assert (work / "bits.a").stat().st_size > 0


def _session_like_repo(tmp_path: Path) -> tuple[Path, Path]:
    """A worktree whose git dir is separate (as a work session's), with two commits."""
    import subprocess

    work = (tmp_path / "work").resolve()
    git_dir = (tmp_path / "gitdirs" / "task-1").resolve()
    git_dir.parent.mkdir(parents=True)
    subprocess.run(
        ["git", "init", "-q", "-b", "task-1", f"--separate-git-dir={git_dir}", str(work)],
        check=True,
    )
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    (work / "README.md").write_text("hello\n")
    subprocess.run(["git", "-C", str(work), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(work), *ident, "commit", "-qm", "init"], check=True)
    (work / "README.md").write_text("hello\nworld\n")
    subprocess.run(["git", "-C", str(work), *ident, "commit", "-qam", "second"], check=True)
    return work, git_dir


def test_turn_git_is_read_only_with_a_private_index_inside_the_real_sandbox(
    tmp_path: Path, real_sandbox: None
) -> None:
    import shutil

    work, git_dir = _session_like_repo(tmp_path)
    refs_before = (git_dir / "refs" / "heads" / "task-1").read_text()
    index_before = (git_dir / "index").read_bytes()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    private = scratch / "git-index"
    shutil.copyfile(git_dir / "index", private)
    commands = {
        "status": ["git", "status", "--short"],
        "diff": ["git", "diff"],
        "log": ["git", "log", "--oneline"],
        "show": ["git", "show", "--stat", "HEAD"],
        "blame": ["git", "blame", "README.md"],
        "restore": ["sh", "-c", "echo broken > README.md && git restore README.md"],
        "checkout_path": ["sh", "-c", "echo broken > README.md && git checkout -- README.md"],
        "rolled_back": ["sh", "-c", "tail -1 README.md"],
        "commit": ["git", "-c", "user.name=c", "-c", "user.email=c@x", "commit", "-qam", "x"],
        "stash": ["sh", "-c", "echo dirty >> README.md && git stash"],
        "reset": ["git", "reset", "--hard", "HEAD~1"],
        "branch": ["git", "branch", "evil"],
        "switch": ["git", "switch", "-c", "evil2"],
    }
    runner = _runner()
    try:
        result = runner.run(
            _turn(
                read_roots=(work, git_dir),
                write_roots=(work,),
                target_worktree=work,
                git_index_file=private,
                timeout_seconds=120,
            ),
            {"smoke": {"cwd": str(work), "commands": commands}},
            scratch=scratch,
        )
    finally:
        runner.close()

    assert result.ok, result.stderr
    assert result.result is not None
    ran = result.result["smoke"]["commands"]
    for name in ("status", "diff", "log", "show", "blame", "restore", "checkout_path"):
        assert ran[name]["rc"] == 0, (name, ran[name])
    assert ran["rolled_back"]["out"] == "world"
    for name in ("commit", "stash", "reset", "branch", "switch"):
        assert ran[name]["rc"] != 0, (name, ran[name])
    # History and the parent's index are untouched by anything the turn did.
    assert (git_dir / "refs" / "heads" / "task-1").read_text() == refs_before
    assert (git_dir / "index").read_bytes() == index_before


def test_a_backgrounded_writer_does_not_outlive_the_turn_inside_the_real_sandbox(
    tmp_path: Path, real_sandbox: None
) -> None:
    import sys
    import time

    work = (tmp_path / "work").resolve()
    work.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    beat = work / "beat"
    # stdio redirected so the probe's capture does not wait on the writer's pipes.
    loop = f"while :; do date +%s%N > '{beat}'; sleep 0.05; done"
    commands = {"bg": ["sh", "-c", f"( {loop} ) >/dev/null 2>&1 </dev/null &"]}
    if sys.platform.startswith("linux"):
        commands["setsid"] = [
            "sh",
            "-c",
            f'setsid sh -c "{loop.replace(str(beat), str(beat) + "2")}" '
            ">/dev/null 2>&1 </dev/null &",
        ]
    runner = _runner()
    try:
        result = runner.run(
            _turn(write_roots=(work,), target_worktree=work, timeout_seconds=60),
            {"smoke": {"cwd": str(work), "commands": commands}},
            scratch=scratch,
        )
        assert result.ok, result.stderr
        time.sleep(0.5)
        written = {p: p.stat().st_mtime_ns for p in work.iterdir()}
        assert beat in written, "the background writer never started"
        time.sleep(1.0)
        assert {p: p.stat().st_mtime_ns for p in work.iterdir()} == written, (
            "a turn process kept writing after run returned"
        )
    finally:
        runner.close()
