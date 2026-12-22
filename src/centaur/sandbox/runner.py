"""Run an agent turn as a nono-sandboxed subprocess (the nono-canonical "pattern C").

The orchestration — the pydantic-graph, state, git worktrees, and the model provider's credential —
stays in the unsandboxed parent. Each agent turn runs as a fresh ``sandboxed_exec`` child confined
by Seatbelt (macOS) / Landlock (Linux). The child:

* reads only the task roots it is given (e.g. the target worktree, read-only for plan and
  read-write for implement/verify), plus the minimal system and Python runtime it needs to start
  and import libraries;
* cannot write anywhere except the roots granted read-write and one scratch directory;
* reaches the network only through nono's filtering proxy, pinned to the configured models'
  provider hosts — the real API key is handed to the child in its environment, but the only
  reachable destinations are those hosts, so they are the whole exfiltration surface.

State crosses the boundary as serialized files: the parent writes ``input.json``, the child writes
``result.json``, and appends progress lines to ``progress.ndjson`` that the parent can tail.

Implement/verify turns also get a build env resolved in the parent: the repo's
``__deps__/<repo_key>`` cache, credential-free host build config, the target JDK and the trust
material for the proxy's intercept CA; see :mod:`centaur.sandbox.buildenv`. What the child needs
from this machine (system read roots, toolchain dirs, PATH order, the CA bundle, env
such as ``DEVELOPER_DIR``) comes from the :class:`~centaur.sandbox.host.HostProfile`; the runner has
no OS- or package-manager-specific knowledge of its own.

After every turn the runner SIGKILLs the turn's process group (the entrypoint records its pid in
``CENTAUR_TURN_PID`` before any turn code runs; only that first write is trusted), so backgrounded
work does not outlive the turn. Where the host profile has a process reaper (Linux: a child
subreaper) it also kills turn processes that escaped the group with ``setsid``, once no turn is in
flight. This is hygiene, not the security boundary (the parent-owned session git dir is): on macOS
a ``setsid`` process can outlive the turn with write access to the worktree and
``__deps__/<repo_key>`` until killed, and on Linux one lives until the parent is quiescent. That
is a content-integrity gap between turns (for example an edit between verify and land), not host
code execution.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import signal
import sys
import sysconfig
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nono_py import (
    AccessMode,
    CapabilitySet,
    ProxyConfig,
    ProxyHandle,
    RouteConfig,
    is_supported,
    sandboxed_exec,
    start_proxy,
)

from centaur.config import ResolvedSandboxPolicy

# The shell gets authenticated proxy URLs. Only the child process gets the separate token variable.
from centaur.sandbox.buildenv import (  # noqa: F401
    _PROXY_ROUTING_VARS,
    PackageIndexes,
    resolve_shell_env,
)
from centaur.sandbox.buildenv.credentials import CredentialRoute, endpoint_rules
from centaur.sandbox.buildenv.hostconfig import _stage_host_configs, _write_private
from centaur.sandbox.buildenv.java import ensure_jdk_truststore
from centaur.sandbox.buildenv.maven import _stage_maven_settings
from centaur.sandbox.host import HostProfile, host_profile

logger = logging.getLogger(__name__)

# CA env vars a build turn's tools read; all point at the runner's copy of the proxy's bundle
# (system roots plus the intercept CA).
_CA_ENV_VARS: tuple[str, ...] = (
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "CURL_CA_BUNDLE",
    "GIT_SSL_CAINFO",
)
_CREDENTIAL_FORMATS: dict[str, str] = {"basic": "Basic {}", "bearer": "Bearer {}"}


class SandboxError(RuntimeError):
    """Raised when a sandboxed agent turn cannot be constructed or run."""


@dataclass(frozen=True)
class AgentTurn:
    """One sandboxed agent-turn invocation.

    * ``module`` — child entrypoint, run as ``python -m <module>``.
    * ``read_roots`` — task-specific read-only roots (e.g. the target worktree).
    * ``write_roots`` — task-specific read-write roots (e.g. the work-session checkout an
      implement or verify turn edits and builds in).
    * ``model_api_key`` / ``model_base_url`` — the parent-resolved provider key and (gateway
      backend only) base URL, exported to the child env as ``CENTAUR_MODEL_KEY`` /
      ``CENTAUR_MODEL_BASE_URL`` so the child builds its own model (see
      :mod:`centaur.agents.model`) and reaches the provider through the proxy (the allowed hosts
      are pinned once on the runner). Never in the payload.
    * ``target_worktree`` — when set, the absolute path of a read-only target-repo checkout mounted
      in the sandbox; exported as ``$CENTAUR_TARGET_WORKTREE`` so the planner's workspace/file tools
      read it. The caller must also include it in ``read_roots`` to grant the sandbox read access.
    * ``otlp_endpoint`` / ``otlp_port`` / ``otlp_project`` — when set, the child exports traces to
      the local Phoenix at ``otlp_endpoint``; the sandbox additionally allow-lists ``otlp_port`` on
      localhost so the otherwise proxy-only child can reach the collector.
    * ``timeout_seconds`` — wall-clock bound for the child.
    * ``max_output_bytes`` — truncation bound on the returned stdout/stderr (a returned-output
      limit, not a memory guard: the child's streams are buffered and returned on exit).
    * ``max_file_size_bytes`` — ``RLIMIT_FSIZE`` for the child: the largest single file it writes.
    * ``deps_root`` — the repo's persistent ``__deps__/<repo_key>`` cache root (implement/verify),
      granted read-write;
      when set, every cache env var points under it (see
      :func:`centaur.sandbox.buildenv.resolve_shell_env`).
    * ``java_home`` — a host JDK granted read-only and exported as ``JAVA_HOME``.
    * ``maven_build`` — the worktree has a root ``pom.xml``: the runner stages a Maven
      ``settings.xml`` in scratch (requires ``deps_root``) and builds the JDK truststore.
    * ``host_maven_settings`` / ``host_configs`` — host build-config PATHS located by the parent
      (``~/.m2/settings.xml``; ``(ecosystem, path)`` for npm/pip), read and staged into scratch by
      :meth:`AgentTurnRunner.run` without any credential (no ``<servers>``, auth lines or URL
      userinfo; those credentials are the runner's proxy routes). Paths only: no secret value
      rides on the turn.
    * ``git_index_file`` — a private copy of the work session's index in scratch
      (:func:`centaur.workspace.copy_session_index`), exported to the shell env as
      ``GIT_INDEX_FILE`` so the turn can roll files back while the session git dir (granted as a
      read root) stays read-only.
    """

    module: str
    model_api_key: str
    model_base_url: str | None = None
    read_roots: tuple[Path, ...] = ()
    write_roots: tuple[Path, ...] = ()
    target_worktree: Path | None = None
    otlp_endpoint: str | None = None
    otlp_port: int | None = None
    otlp_project: str = "centaur"
    timeout_seconds: float = 300.0
    max_output_bytes: int = 1 * 1024 * 1024
    max_file_size_bytes: int = 8 * 1024 * 1024
    deps_root: Path | None = None
    java_home: Path | None = None
    maven_build: bool = False
    host_maven_settings: Path | None = None
    host_configs: tuple[tuple[str, Path], ...] = ()
    package_indexes: PackageIndexes | None = None
    git_index_file: Path | None = None


@dataclass
class AgentTurnResult:
    """Outcome of a sandboxed agent turn: parsed result JSON plus raw streams and observability.

    ``metrics`` is the child-written model metrics (``metrics.json``, from the pydantic-ai run
    object) or ``None`` when the child wrote none. ``diagnostics`` is nono's per-exec
    ``session_diagnostics()`` for THIS turn (denials/violations scoped to one ``sandboxed_exec``, so
    it is correct under concurrent turns — unlike the shared proxy's drain).
    """

    exit_code: int
    result: dict[str, Any] | None
    stdout: str
    stderr: str
    metrics: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


# Host tools the sandbox child must reach wherever they are installed:
#   git — the harness FileSystem search tool execs it for .gitignore-aware enumeration (on macOS,
#         without a real one on PATH it resolves to the Apple stub /usr/bin/git, which pops the
#         "install command line developer tools" dialog).
#   uv  — the implement bootstrap/test turns run `uv sync` / `uv run`; uv commonly lives under
#         ~/.local/bin, which no provider covers.
# Each is resolved in the unsandboxed parent via shutil.which, so the location is correct across
# install layouts rather than hardcoded.
_CHILD_TOOLS: tuple[str, ...] = ("git", "uv")


def _tool_bin_dirs() -> list[Path]:
    """Directories holding the extra host tools the child needs (``git``, ``uv``), resolved now.

    The directory ``which`` reports (e.g. ``/opt/homebrew/bin``, ``~/.local/bin``) — the canonical
    bin, not a resolved symlink target — so sibling tools in it are reachable too. Deduplicated,
    existing dirs only. Used both for the child PATH and (as read roots) to permit the exec.
    """
    dirs: list[Path] = []
    for tool in _CHILD_TOOLS:
        found = shutil.which(tool)
        if not found:
            continue
        bin_dir = Path(found).parent
        if bin_dir.is_dir() and bin_dir not in dirs:
            dirs.append(bin_dir)
    return dirs


def _child_path(profile: HostProfile | None = None) -> str:
    """PATH for the sandbox child: venv bin, toolchain dirs, git/uv dirs, then the system.

    The order is laid out by :meth:`HostProfile.child_path`: the venv's bin first, then toolchain
    bin dirs the host providers found (Homebrew, a Node version manager, rustup), then the dirs of
    the real ``git``/``uv`` on the parent's PATH, then the host's pre-system dirs (macOS's developer
    ``usr/bin``, so the real ``make``/``clang`` beat Apple's TMPDIR-swapping shims), then
    ``/usr/bin`` and ``/bin``, then fallbacks such as uv-managed interpreters.
    """
    profile = profile or host_profile()
    return profile.child_path(first=(Path(sys.prefix) / "bin",), extra_tools=_tool_bin_dirs())


def _python_paths() -> list[str]:
    """PYTHONPATH the child needs: this package's src plus the venv site-packages."""
    pkg_src = Path(__file__).resolve().parents[2]  # .../src
    seen: dict[str, None] = {}
    for entry in (str(pkg_src), sysconfig.get_path("purelib"), sysconfig.get_path("platlib")):
        if entry:
            seen.setdefault(entry, None)
    return list(seen)


def _runtime_read_roots() -> list[Path]:
    """Python runtime trees the child must read to start and import libraries."""
    roots: list[Path] = []
    candidates = [Path(sys.prefix), Path(sys.base_prefix), *(Path(p) for p in _python_paths())]
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved.is_dir() and resolved not in roots:
            roots.append(resolved)
    return roots


def _build_capabilities(
    turn: AgentTurn,
    scratch: Path,
    proxy: ProxyHandle,
    loopback_ports: tuple[int, ...] = (),
    profile: HostProfile | None = None,
    trust_dir: Path | None = None,
) -> CapabilitySet:
    caps = CapabilitySet()
    profile = profile or host_profile()
    # What this host needs (system roots, toolchain trees, the developer dir, the CA bundle and
    # device files), resolved and filtered to existing paths by the host providers.
    for root in profile.read_dirs:
        caps.allow_path(str(root), AccessMode.READ)
    for file in profile.read_files:
        caps.allow_file(str(file), AccessMode.READ)
    if profile.ca_bundle is not None:
        # Grant the bundle's directory, not just the file: a subprocess (uv, curl, pip) opens it
        # through a symlink such as /etc/ssl/cert.pem and must be able to follow it.
        caps.allow_file(str(profile.ca_bundle), AccessMode.READ)
        caps.allow_path(str(profile.ca_bundle.parent), AccessMode.READ)
    for device in profile.rw_files:
        caps.allow_file(str(device), AccessMode.READ_WRITE)
    for root in _runtime_read_roots():
        caps.allow_path(str(root), AccessMode.READ)
    # The dirs holding git/uv (so the child can exec them; also on the child PATH). Read-only.
    # Host uv-managed interpreters are granted read-only by the uv-python host provider.
    for bin_dir in _tool_bin_dirs():
        caps.allow_path(str(bin_dir), AccessMode.READ)
    for root in turn.read_roots:
        caps.allow_path(str(_require_dir(root, "read root")), AccessMode.READ)
    for root in turn.write_roots:
        caps.allow_path(str(_require_dir(root, "write root")), AccessMode.READ_WRITE)
    caps.allow_path(str(scratch), AccessMode.READ_WRITE)
    # The repo's persistent dependency cache (implement/verify only) and the selected host JDK.
    if turn.deps_root is not None:
        caps.allow_path(str(_require_dir(turn.deps_root, "deps root")), AccessMode.READ_WRITE)
    if turn.java_home is not None:
        caps.allow_path(str(_require_dir(turn.java_home, "java home")), AccessMode.READ)
    # The parent-owned trust material (CA bundle and JDK truststore), read-only.
    if trust_dir is not None:
        caps.allow_path(str(_require_dir(trust_dir, "trust dir")), AccessMode.READ)
    caps.proxy_only(proxy)
    # Alongside proxy-only (gateway) egress, allow-list the local Phoenix collector port so the
    # child can export traces over localhost. This composes with proxy_only; nothing else opens.
    if turn.otlp_endpoint and turn.otlp_port:
        caps.allow_localhost_port(turn.otlp_port)
    # Loopback TCP (connect + bind) for the configured ports: agent-started services (redis/pg) and
    # in-process test servers (supertest). A ``0`` entry means any ephemeral port. Separate axis
    # from the proxy allow-list: proxy_only blocks ALL non-proxy sockets at the kernel level, so a
    # local service is unreachable without an explicit port grant here. Idempotent if a port repeats
    # the OTLP grant above.
    for port in loopback_ports:
        caps.allow_localhost_port(port)
    return caps


def _require_dir(path: Path, label: str) -> Path:
    try:
        return path.resolve(strict=True)
    except OSError as exc:
        raise SandboxError(f"agent-turn {label} does not exist: {path}") from exc


def _confined_env(turn: AgentTurn, scratch: Path, proxy: ProxyHandle) -> dict[str, str]:
    """Child process variables, including the model key and parent/child file locations.

    The shell receives only :func:`centaur.sandbox.buildenv.resolve_shell_env`. Both environments
    include the proxy URLs with nono's local session credentials.
    """
    env = {
        "HOME": "/var/empty",
        # venv bin + toolchain and git/uv dirs + pre-system dirs + system; see _child_path.
        "PATH": _child_path(),
        "LC_ALL": "C",
        "PYTHONPATH": os.pathsep.join(_python_paths()),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        # Parent <-> child contract.
        "CENTAUR_TURN_INPUT": str(scratch / "input.json"),
        "CENTAUR_TURN_RESULT": str(scratch / "result.json"),
        "CENTAUR_TURN_PROGRESS": str(scratch / "progress.ndjson"),
        # Where the child writes its model metrics for the parent's toollog (best-effort).
        "CENTAUR_TURN_METRICS": str(scratch / "metrics.json"),
        # Where the entrypoint records its pid first thing, for the turn's process-group kill.
        "CENTAUR_TURN_PID": str(scratch / _TURN_PID_FILE),
        # The model provider's per-turn key; the provider is reached through the proxy.
        "CENTAUR_MODEL_KEY": turn.model_api_key,
    }
    if turn.model_base_url is not None:
        env["CENTAUR_MODEL_BASE_URL"] = turn.model_base_url
    if turn.target_worktree is not None:
        env["CENTAUR_TARGET_WORKTREE"] = str(turn.target_worktree)
    if turn.otlp_endpoint:
        env["CENTAUR_OTLP_ENDPOINT"] = turn.otlp_endpoint
        env["CENTAUR_OTLP_PROJECT"] = turn.otlp_project
    # Add the full proxy environment, including the standalone NONO_PROXY_TOKEN variable.
    for key, value in proxy.sandbox_env():
        env.setdefault(key, value)
    return env


def _turn_shell_env(
    turn: AgentTurn,
    scratch: Path,
    proxy: ProxyHandle,
    *,
    maven_settings: Path | None = None,
    staged_configs: Sequence[tuple[str, Path]] = (),
    truststore: Path | None = None,
    ca_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """``resolve_shell_env`` for ``turn`` (its deps root / JDK) plus what the runner staged.

    A turn with a private index copy also gets ``GIT_INDEX_FILE`` pointing at it.
    """
    env = resolve_shell_env(
        scratch,
        proxy,
        deps_root=turn.deps_root,
        java_home=turn.java_home,
        maven_settings=maven_settings,
        staged_configs=staged_configs,
        package_indexes=turn.package_indexes,
        truststore=truststore,
        ca_env=ca_env,
    )
    if turn.git_index_file is not None:
        env["GIT_INDEX_FILE"] = str(turn.git_index_file)
    return env


def _child_env(
    turn: AgentTurn,
    scratch: Path,
    proxy: ProxyHandle,
    *,
    maven_settings: Path | None = None,
    staged_configs: Sequence[tuple[str, Path]] = (),
    truststore: Path | None = None,
    ca_env: Mapping[str, str] | None = None,
) -> list[tuple[str, str]]:
    """The child PROCESS env: ``shell_safe`` (also handed to the Coder shell) ∪ ``confined``.

    The routing, CA and TMPDIR values from ``shell_safe`` take precedence. The process also gets
    the model key, runtime wiring and standalone proxy token variable.
    """
    env = _turn_shell_env(
        turn,
        scratch,
        proxy,
        maven_settings=maven_settings,
        staged_configs=staged_configs,
        truststore=truststore,
        ca_env=ca_env,
    )
    for key, value in _confined_env(turn, scratch, proxy).items():
        env.setdefault(key, value)
    return list(env.items())


_proxy_env_lock = threading.Lock()


@contextmanager
def _proxy_worker_threads(threads: int) -> Iterator[None]:
    """Set ``TOKIO_WORKER_THREADS`` while a nono proxy starts, then restore the parent's env.

    tokio reads the variable only while ``start_proxy`` builds the proxy's runtime, so the
    configured value overrides an exported one for that moment only. Afterwards the previous value
    is restored (or the variable removed if it was unset), also when the start fails, so the
    parent's own subprocesses (git, gh, ``api_key_command``) and any exported value are untouched.
    Turn children are unaffected: their env is built explicitly. One lock serialises the env write
    and the proxy start across runners.
    """
    with _proxy_env_lock:
        previous = os.environ.get("TOKIO_WORKER_THREADS")
        os.environ["TOKIO_WORKER_THREADS"] = str(threads)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("TOKIO_WORKER_THREADS", None)
            else:
                os.environ["TOKIO_WORKER_THREADS"] = previous


class AgentTurnRunner:
    """Run agent turns as nono-sandboxed subprocesses, sharing one filtering proxy.

    The proxy is started once and pins the network. Egress is the union of:

    * **derived hosts** (positional ``allowed_hosts``): the structurally-required hosts the caller
      always needs — the provider hosts of the configured models (``Settings.model_hosts``). These
      are never operator-configurable, so editing the egress policy can't lock out a model provider.
    * **the policy's additive layer** (``policy.egress_allow``): extra hosts the operator allows per
      profile. ``policy.allow_all_egress`` opens egress entirely (a loud, auditable escape hatch),
      and ``policy.loopback_ports`` grants loopback TCP for agent-started services / in-process test
      servers (a separate axis from the proxy allow-list — see ``_build_capabilities``).

    Build credentials (Maven/npm/pip) are ``credential_routes`` resolved in the parent before the
    runner starts (:func:`centaur.sandbox.buildenv.prepare_build_credentials`). With
    ``build_state_dir`` (implement/verify runners), each route becomes a nono ``RouteConfig`` on its
    registry host whose credential nono loads from a ``file://`` key in a parent-only 0700 dir
    under ``build_state_dir/proxy`` (0600 files). nono reads them at ``start_proxy``, so they are
    deleted as soon as it returns (or fails); the private dir goes once the trust bundle is
    copied. The proxy TLS-intercepts routed hosts (``intercept_ca_dir``; other hosts stay plain
    CONNECT) and injects the credential only on GET/HEAD under the route's path prefix, so writes
    (publish, deploy) get none and the turn never sees a value. There is no reverse-mode route or
    URL rewriting: those force a host into L7 filtering and break other toolchains sharing it.

    Build turns trust the intercept CA through a parent-written copy of the proxy's CA bundle (and
    the JDK truststore built from it) in ``build_state_dir/trust/<fingerprint>``, granted READ.
    Each proxy start mints a fresh CA, so the dir is keyed by the bundle's fingerprint: concurrent
    runners never share or overwrite trust material. It is removed on :meth:`close`. nono exposes
    a bundle only when routes exist; without one the host profile's system bundle is copied the
    same way (keyed by its own fingerprint, kept across runners), so Java and Maven turns still
    get a truststore with the host's roots, and the shell CA env stays the host default.

    The planner and implement tools build SEPARATE runners (tight ``plan`` profile vs. the broader
    ``implement`` profile), so the planner's proxy is never widened by implement's policy. Children
    stay filesystem-confined to their granted roots and hold only the model key in env
    (git creds stay in the parent) regardless of egress.

    Each proxy's tokio worker pool is capped at ``policy.proxy_worker_threads`` (see
    :func:`_proxy_worker_threads`), because every turn is forked from this process.
    """

    def __init__(
        self,
        *allowed_hosts: str,
        policy: ResolvedSandboxPolicy | None = None,
        credential_routes: Sequence[CredentialRoute] = (),
        build_state_dir: Path | None = None,
    ) -> None:
        self._private_dir: Path | None = None
        self._trust_dir: Path | None = None
        self._ca_bundle: Path | None = None
        self._intercepting = False
        self._start(allowed_hosts, policy, credential_routes, build_state_dir)

    def _start(
        self,
        allowed_hosts: Sequence[str],
        policy: ResolvedSandboxPolicy | None,
        credential_routes: Sequence[CredentialRoute],
        build_state_dir: Path | None,
    ) -> None:
        if not is_supported():
            raise SandboxError("nono sandbox is not supported on this platform")
        _enable_reaper()
        policy = policy or ResolvedSandboxPolicy()
        allow_all = policy.allow_all_egress
        # Derived (always-allowed) hosts + the policy's additive egress list, deduped, order-stable.
        derived = [host for host in allowed_hosts if host]
        seen: dict[str, None] = {}
        for host in (*derived, *policy.egress_allow):
            if host:
                seen.setdefault(host, None)
        hosts = list(seen)
        if not hosts and not allow_all:
            raise SandboxError("at least one allowed host is required to start the sandbox proxy")
        self._policy = policy
        self._loopback_ports = policy.loopback_ports
        # nono's allowed_hosts proxy uses CONNECT tunneling: the child does real end-to-end TLS to
        # each listed host. Hosts are matched exactly (leading-``*.`` wildcard supported).
        # allow_all opens egress entirely (the policy escape hatch). A build runner adds
        # interception: hosts with a credential route are TLS-intercepted, the rest stay CONNECT.
        kwargs: dict[str, Any] = (
            {"allow_all_hosts": True} if allow_all else {"allowed_hosts": hosts}
        )
        if build_state_dir is None:
            with _proxy_worker_threads(policy.proxy_worker_threads):
                self._proxy: ProxyHandle = start_proxy(ProxyConfig(**kwargs))
            return
        proxy_root = build_state_dir / "proxy"
        proxy_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        private = Path(tempfile.mkdtemp(dir=proxy_root))
        self._private_dir = private
        keys: list[Path] = []
        try:
            routes = _route_configs(private, credential_routes, keys)
            ca_dir = private / "ca"
            ca_dir.mkdir(mode=0o700)
            with _proxy_worker_threads(policy.proxy_worker_threads):
                self._proxy = start_proxy(
                    ProxyConfig(**kwargs, routes=routes, intercept_ca_dir=str(ca_dir))
                )
        except BaseException:
            shutil.rmtree(private, ignore_errors=True)
            self._private_dir = None
            raise
        finally:
            # nono reads route credentials at start; the files are not needed afterwards.
            for key in keys:
                key.unlink(missing_ok=True)
        try:
            _check_route_diagnostics(self._proxy, credential_routes)
            self._trust_dir, self._ca_bundle, self._intercepting = _copy_trust_bundle(
                self._proxy, build_state_dir
            )
            # The trust bundle is copied; nono's CA dir (and its key) is no longer needed on disk.
            shutil.rmtree(private, ignore_errors=True)
            self._private_dir = None
        except BaseException:
            self.close()
            raise

    @property
    def policy(self) -> ResolvedSandboxPolicy:
        """The resolved sandbox policy this runner enforces (for prompt rendering + toollog)."""
        return self._policy

    def run(self, turn: AgentTurn, payload: Mapping[str, Any], *, scratch: Path) -> AgentTurnResult:
        """Run one agent turn. ``payload`` is serialized in; the result JSON is parsed out.

        ``scratch`` is a caller-owned writable directory (outside every read root) holding the
        input, result, and progress files. The caller may tail the progress file while this blocks.

        Before the payload is written, the turn's build config is staged into scratch (0600): for a
        Maven build with a deps root, the ``settings.xml`` (nono proxies + host sections, no
        ``<servers>``) and sanitized copies of the located host npm/pip config. The generated
        Maven proxies and shell proxy URLs carry nono's session token. Host registry credentials
        stay with the proxy. A Java or Maven turn on a build runner gets the JDK
        truststore built from the runner's CA bundle.
        """
        scratch = scratch.resolve()
        truststore: Path | None = None
        if (
            self._trust_dir is not None
            and self._ca_bundle is not None
            and (turn.java_home is not None or turn.maven_build)
        ):
            truststore = ensure_jdk_truststore(self._trust_dir, turn.java_home, self._ca_bundle)
        # Only an intercept bundle overrides the CA env; the host-bundle fallback (no routes)
        # leaves the host defaults of resolve_shell_env as they are.
        ca_env = (
            {var: str(self._ca_bundle) for var in _CA_ENV_VARS}
            if self._ca_bundle is not None and self._intercepting
            else {}
        )
        maven_settings: Path | None = None
        if turn.deps_root is not None and turn.maven_build:
            maven_settings = _stage_maven_settings(
                scratch,
                self._proxy,
                host_settings=turn.host_maven_settings,
            )
        staged = _stage_host_configs(scratch, turn.host_configs)
        # Hand the resolved shell_safe env across the boundary as a reserved payload key (popped by
        # the child before stage validation, like _trace_id): so the Coder's inner Shell gets the
        # SAME execution config the parent set on the process — one source, no drift.
        shell_env = _turn_shell_env(
            turn,
            scratch,
            self._proxy,
            maven_settings=maven_settings,
            staged_configs=staged,
            truststore=truststore,
            ca_env=ca_env,
        )
        job = {**dict(payload), "_shell_env": shell_env}
        (scratch / "input.json").write_text(json.dumps(job), encoding="utf-8")
        (scratch / "progress.ndjson").touch()

        caps = _build_capabilities(
            turn, scratch, self._proxy, self._loopback_ports, trust_dir=self._trust_dir
        )
        env = _child_env(
            turn,
            scratch,
            self._proxy,
            maven_settings=maven_settings,
            staged_configs=staged,
            truststore=truststore,
            ca_env=ca_env,
        )
        watcher = _TurnPidWatcher(scratch / _TURN_PID_FILE)
        _turn_started()
        try:
            watcher.start()
            try:
                exec_result = sandboxed_exec(
                    caps,
                    [sys.executable, "-B", "-m", turn.module],
                    cwd=str(scratch),
                    timeout_secs=turn.timeout_seconds,
                    env=env,
                    inherit_env=False,
                    max_file_size_bytes=turn.max_file_size_bytes,
                )
            except (RuntimeError, ValueError) as exc:
                raise SandboxError(f"sandboxed agent turn could not run: {exc}") from exc
            finally:
                _kill_turn_group(watcher.leader())
        finally:
            _turn_finished()

        stdout = _truncate(exec_result.stdout, turn.max_output_bytes)
        stderr = _truncate(exec_result.stderr, turn.max_output_bytes)
        result = _read_result(scratch / "result.json")
        metrics = _read_result(scratch / "metrics.json")
        # Per-exec sandbox view (denials/violations) for THIS turn: parallel-safe, unlike draining
        # the shared proxy. Best-effort — never let an observability read fail the turn.
        diagnostics = _session_diagnostics(exec_result)
        return AgentTurnResult(
            exec_result.exit_code, result, stdout, stderr, metrics=metrics, diagnostics=diagnostics
        )

    def close(self) -> None:
        """Shut the proxy down and remove the credential files and this runner's trust dir."""
        try:
            self._proxy.shutdown()
        finally:
            # A host-bundle trust dir (no intercept CA) is keyed by the shared host bundle and may
            # be in use by another runner, so it stays; an intercept CA's dir is this runner's own.
            trust_dir = self._trust_dir if self._intercepting else None
            for path in (self._private_dir, trust_dir):
                if path is not None:
                    shutil.rmtree(path, ignore_errors=True)
            self._private_dir = self._trust_dir = self._ca_bundle = None
            self._intercepting = False


_TURN_PID_FILE = "turn.pid"
# How long the watcher waits for the entrypoint's pid; the entrypoint writes it before anything
# else, so this only bounds interpreter start-up.
_TURN_PID_DEADLINE_SECONDS = 30.0
_TURN_PID_POLL_SECONDS = 0.01


class _TurnPidWatcher:
    """Capture the turn entrypoint's pid from its FIRST write to ``CENTAUR_TURN_PID``.

    The entrypoint writes the file atomically before any turn code runs, so the first value that
    parses is ours; any later rewrite (by turn code) is ignored. The pid is kept only if it leads
    its own process group, distinct from the parent's, so a forged value cannot name the parent.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._pid: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, name="turn-pid-watcher", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _watch(self) -> None:
        deadline = time.monotonic() + _TURN_PID_DEADLINE_SECONDS
        while not self._stop.is_set() and time.monotonic() < deadline:
            try:
                pid = int(self._path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                time.sleep(_TURN_PID_POLL_SECONDS)
                continue
            try:
                leads_group = os.getpgid(pid) == pid and pid != os.getpgrp()
            except OSError:
                leads_group = False
            if leads_group:
                self._pid = pid
            else:
                logger.warning("turn pid %s is not a separate process-group leader; skipping", pid)
            return

    def leader(self) -> int | None:
        """Stop watching; the captured group leader, or ``None`` (logged) when there is none."""
        self._stop.set()
        self._thread.join()
        if self._pid is None:
            logger.warning("no turn pid was captured; the turn's process group is not killed")
        return self._pid


def _kill_turn_group(pgid: int | None) -> None:
    """SIGKILL the turn's process group (backgrounded work included); a gone group is fine."""
    if pgid is None:
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


_turns_lock = threading.Lock()
_turns_in_flight = 0
_reaper_enabled = False


def _enable_reaper() -> None:
    """Enable the host's process reaper (Linux subreaper) once per process, if it has one."""
    global _reaper_enabled
    reaper = host_profile().process_reaper
    with _turns_lock:
        if reaper is None or _reaper_enabled:
            return
        reaper.enable()
        _reaper_enabled = True


def _turn_started() -> None:
    global _turns_in_flight
    with _turns_lock:
        _turns_in_flight += 1


def _turn_finished() -> None:
    """Drop the in-flight count; at zero, reap escaped turn processes (never a running turn's)."""
    global _turns_in_flight
    with _turns_lock:
        _turns_in_flight -= 1
        if _turns_in_flight or not _reaper_enabled:
            return
        reaper = host_profile().process_reaper
        if reaper is None:
            return
        try:
            reaper.reap()
        except OSError as exc:  # hygiene only; never fail the turn over it
            logger.warning("reaping escaped turn processes failed: %s", exc)


def _route_configs(
    private: Path, routes: Sequence[CredentialRoute], keys: list[Path]
) -> list[RouteConfig]:
    """One nono ``RouteConfig`` per route, its value written to ``private/cred-<n>`` (0600).

    Each written file is appended to ``keys`` (even if a later route fails) so the caller can
    remove it once ``start_proxy`` has returned. The route's upstream is the bare registry host
    (no reverse-mode path or URL rewriting); the credential is injected as ``Authorization`` only
    on GET/HEAD under the route's path prefix.
    """
    configs: list[RouteConfig] = []
    for n, route in enumerate(routes):
        key = private / f"cred-{n}"
        keys.append(key)
        _write_private(key, route.value.encode())
        configs.append(
            RouteConfig(
                prefix=f"centaur-{route.ecosystem}-{n}",
                upstream=f"https://{route.host}",
                credential_key=f"file://{key}",
                inject_header="Authorization",
                credential_format=_CREDENTIAL_FORMATS[route.kind],
                endpoint_rules=endpoint_rules(route.path_prefix),
            )
        )
    return configs


def _check_route_diagnostics(proxy: ProxyHandle, routes: Sequence[CredentialRoute]) -> None:
    """Raise :class:`SandboxError` when nono could not load a route credential (names no value)."""
    if not routes:
        return
    diagnostics = getattr(proxy, "diagnostics", None)
    found = diagnostics() if callable(diagnostics) else []
    labels = {f"centaur-{r.ecosystem}-{n}": r for n, r in enumerate(routes)}
    for diag in found:
        if diag.get("code") != "credential_not_found" and diag.get("severity") != "error":
            continue
        route = labels.get(str(diag.get("route_prefix", "")))
        where = f"{route.host}{route.path_prefix}" if route else str(diag.get("route_prefix", ""))
        raise SandboxError(
            f"sandbox proxy could not load the credential route for {where}: {diag.get('code')}"
        )


def _copy_trust_bundle(
    proxy: ProxyHandle, state_dir: Path
) -> tuple[Path | None, Path | None, bool]:
    """Copy the turn CA bundle into ``state_dir/trust/<fingerprint>``; return (dir, bundle, ic).

    The source is the proxy's bundle (system roots plus this proxy's intercept CA; ``ic`` True)
    or, when the proxy exposes none (nono does so only with routes), the host profile's system
    bundle (``ic`` False), so Java and Maven turns still get a truststore with the host's private
    roots. The copy is written by the parent, so turns are granted only parent-written trust
    material, never nono's CA dir. ``(None, None, False)`` when there is no bundle at all.
    """
    source = proxy.env_vars().get("SSL_CERT_FILE")
    intercepting = bool(source)
    if not source:
        host_bundle = host_profile().ca_bundle
        if host_bundle is None:
            return None, None, False
        source = str(host_bundle)
    data = Path(source).read_bytes()
    trust_root = state_dir / "trust"
    trust_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    trust_dir = trust_root / hashlib.sha256(data).hexdigest()[:16]
    trust_dir.mkdir(mode=0o755, exist_ok=True)
    bundle = trust_dir / "ca-bundle.pem"
    tmp = trust_dir / f".ca-bundle.pem.tmp-{os.getpid()}"
    tmp.write_bytes(data)
    os.replace(tmp, bundle)
    return trust_dir, bundle, intercepting


def _session_diagnostics(exec_result: Any) -> dict[str, Any] | None:
    """nono's per-exec ``session_diagnostics()`` as a dict, or ``None`` if unavailable."""
    try:
        diagnostics = exec_result.session_diagnostics()
    except Exception:  # noqa: BLE001 - observability is best-effort; never fail the turn
        return None
    return dict(diagnostics) if isinstance(diagnostics, Mapping) else None


def _read_result(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _truncate(raw: bytes | str, limit: int) -> str:
    data = raw.encode("utf-8", "replace") if isinstance(raw, str) else raw
    text = data[:limit].decode("utf-8", errors="replace")
    return text if len(data) <= limit else text + "\n[output truncated]"
