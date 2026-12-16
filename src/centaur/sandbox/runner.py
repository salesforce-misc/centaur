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

Implement/verify turns also get a build env resolved in the parent — the ``__deps__`` caches, reused
host build config, the target JDK and its truststore; see :mod:`centaur.sandbox.buildenv`. Host
facts both halves need (the CA bundle, ``DEVELOPER_DIR``) live in :mod:`centaur.sandbox._host`.

The child PATH puts ``$DEVELOPER_DIR/usr/bin`` ahead of ``/usr/bin`` so ``make`` and the other
developer tools run the real binary, which keeps the turn's ``TMPDIR``, not Apple's shim.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import sysconfig
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nono_py import (
    AccessMode,
    CapabilitySet,
    ProxyConfig,
    ProxyHandle,
    is_supported,
    sandboxed_exec,
    start_proxy,
)

from centaur.config import ResolvedSandboxPolicy
from centaur.sandbox._host import _developer_dir, _system_ca_bundle

# _PROXY_ROUTING_VARS defines the routing/confined split: the routing vars ride in shell_safe (see
# resolve_shell_env); the rest of the proxy env (the token) only in _confined_env.
from centaur.sandbox.buildenv import (  # noqa: F401
    _PROXY_ROUTING_VARS,
    PackageIndexes,
    resolve_shell_env,
)
from centaur.sandbox.buildenv.hostconfig import _stage_host_configs
from centaur.sandbox.buildenv.maven import _stage_maven_settings

logger = logging.getLogger(__name__)


class SandboxError(RuntimeError):
    """Raised when a sandboxed agent turn cannot be constructed or run."""


# Minimal system read roots a sandboxed Python turn needs to start the interpreter, resolve the
# dyld shared cache, load system libraries, verify TLS, and run git/coreutils. Deliberately narrow:
# nothing under /Users, /Library (beyond Apple), keychains, or other runs' state is granted, so it
# is denied by never being granted. Only existing directories are added.
_SYSTEM_READ_ROOTS: tuple[str, ...] = (
    "/usr/lib",
    "/usr/libexec",
    "/System",
    "/Library/Apple",
    "/private/var/db/dyld",
    "/var/db/dyld",
    "/usr/bin",
    "/bin",
    "/usr/sbin",
    "/sbin",
    "/private/var/select",
    "/private/etc/ssl",
    "/etc/ssl",
    "/usr/share",
    "/opt/homebrew",
    # Timezone database: ``/usr/share/zoneinfo`` is a symlink to ``/var/db/timezone/zoneinfo`` on
    # macOS, so granting ``/usr/share`` alone does not let the child follow it (zoneinfo lookups
    # fail with "No time zone found"). Grant the target too. Only added if it exists.
    "/var/db/timezone",
    # Xcode Command Line Tools: the macOS ``git`` shim resolves the active developer dir here, and
    # tools like git/clang live under it. Without it ``git`` fails with an xcode-select error.
    "/Library/Developer/CommandLineTools",
)

# Device files every command expects. ``/dev/null`` must be read-write (git opens it rw); these are
# granted individually so no broader ``/dev`` access is opened.
_SYSTEM_RW_FILES: tuple[str, ...] = ("/dev/null",)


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
    * ``deps_root`` — the persistent ``__deps__`` cache root (implement/verify), granted read-write;
      when set, every cache env var points under it (see
      :func:`centaur.sandbox.buildenv.resolve_shell_env`).
    * ``java_home`` — a host JDK granted read-only and exported as ``JAVA_HOME``.
    * ``maven_build`` — the worktree has a root ``pom.xml``: the runner stages a Maven
      ``settings.xml`` in scratch (requires ``deps_root``).
    * ``host_maven_settings`` / ``host_configs`` — host build-config PATHS located by the parent
      (``~/.m2/settings.xml``; ``(ecosystem, path)`` for npm/pip), read and staged into scratch by
      :meth:`AgentTurnRunner.run`. The Maven ``settings.xml`` keeps plaintext server credentials and
      strips encrypted/interpolated ones; npm/pip configs are copied verbatim. Paths only — no
      secret value rides on the turn.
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


# Host tools the sandbox child must reach that are not guaranteed on the system PATH:
#   git — the harness FileSystem search tool execs it for .gitignore-aware enumeration; without a
#         real one on PATH it resolves to the Apple stub /usr/bin/git, which pops the "install
#         command line developer tools" dialog.
#   uv  — the implement bootstrap/test turns run `uv sync` / `uv run`; uv commonly lives under
#         ~/.local/bin, which is neither on the child PATH nor a read root.
# Each is resolved in the unsandboxed parent via shutil.which, so the location is correct across
# install layouts / platforms rather than hardcoded.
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


def _child_path() -> str:
    """PATH for the sandbox child: venv bin, host tool dirs (git/uv), developer ``usr/bin``, system.

    Prepending the dirs of the real ``git`` and ``uv`` (see ``_CHILD_TOOLS``) makes those execs
    resolve to working binaries inside the sandbox — without git, the search tool hits the Apple
    stub and pops the Xcode CLT dialog; without uv, the implement bootstrap can't ``uv sync``.
    Resolved at runtime; if a tool is absent its dir is not added (git → search falls back to find).

    The active developer dir's ``usr/bin`` (``$DEVELOPER_DIR/usr/bin``, already a read root) goes
    just before the first ``/usr/bin``: the ``/usr/bin`` shims (``make``, ``clang``, ``python3``)
    replace ``TMPDIR`` with the per-user ``/var/folders`` dir, which the sandbox does not grant, so
    everything they run fails; the real tools keep the turn's ``TMPDIR``. It sits after the tool
    dirs because the developer-tools ``git`` reads ``/etc/gitconfig``, which the sandbox denies, so
    a homebrew git must still win. No developer dir (e.g. Linux) → no entry.
    """
    entries = [str(Path(sys.prefix) / "bin")]
    for bin_dir in _tool_bin_dirs():
        entry = str(bin_dir)
        if entry not in entries:
            entries.append(entry)
    entries += ["/usr/bin", "/bin"]
    dev_dir = _developer_dir()
    if dev_dir is not None:
        dev_bin = dev_dir / "usr" / "bin"
        if dev_bin.is_dir() and str(dev_bin) not in entries:
            entries.insert(entries.index("/usr/bin"), str(dev_bin))
    return os.pathsep.join(entries)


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


def _existing_dirs(paths: Sequence[str]) -> list[Path]:
    seen: dict[Path, None] = {}
    for raw in paths:
        try:
            resolved = Path(raw).resolve(strict=True)
        except OSError:
            continue
        if resolved.is_dir():
            seen.setdefault(resolved, None)
    return list(seen)


def _build_capabilities(
    turn: AgentTurn,
    scratch: Path,
    proxy: ProxyHandle,
    loopback_ports: tuple[int, ...] = (),
) -> CapabilitySet:
    caps = CapabilitySet()
    for root in _existing_dirs(_SYSTEM_READ_ROOTS):
        caps.allow_path(str(root), AccessMode.READ)
    for root in _runtime_read_roots():
        caps.allow_path(str(root), AccessMode.READ)
    # The dirs holding git/uv (so the child can exec them; also on the child PATH). Read-only.
    # uv-managed interpreters live under __deps__/uv-python (UV_PYTHON_INSTALL_DIR), granted below.
    for bin_dir in _tool_bin_dirs():
        caps.allow_path(str(bin_dir), AccessMode.READ)
    # The active developer dir, so the /usr/bin libxcselect shims (make/otool/clang/…) can re-exec
    # the real tool under it instead of failing and popping the CLT install dialog. The CLT path is
    # already a system read root, but a full-Xcode host points elsewhere, so grant the resolved dir
    # explicitly. See _developer_dir / _child_env (DEVELOPER_DIR).
    dev_dir = _developer_dir()
    if dev_dir is not None:
        caps.allow_path(str(dev_dir), AccessMode.READ)
    for root in turn.read_roots:
        caps.allow_path(str(_require_dir(root, "read root")), AccessMode.READ)
    for root in turn.write_roots:
        caps.allow_path(str(_require_dir(root, "write root")), AccessMode.READ_WRITE)
    # The system CA bundle. ``/etc/ssl/cert.pem`` is often a symlink (for example to a
    # corporate CA bundle elsewhere on disk). Python's own TLS works from the resolved file, but
    # a subprocess (uv, curl, pip) opens the bundle via the ``/etc/ssl/cert.pem`` path and must be
    # able to FOLLOW the symlink — so grant the resolved bundle's directory, not just the file, or
    # TLS fails with UnknownIssuer / "error setting certificate verify locations".
    ca = _system_ca_bundle()
    if ca is not None:
        caps.allow_file(str(ca), AccessMode.READ)
        if ca.parent.is_dir():
            caps.allow_path(str(ca.parent), AccessMode.READ)
    for device in _SYSTEM_RW_FILES:
        if Path(device).exists():
            caps.allow_file(device, AccessMode.READ_WRITE)
    caps.allow_path(str(scratch), AccessMode.READ_WRITE)
    # The persistent dependency caches (implement/verify only) and the selected host JDK.
    if turn.deps_root is not None:
        caps.allow_path(str(_require_dir(turn.deps_root, "deps root")), AccessMode.READ_WRITE)
    if turn.java_home is not None:
        caps.allow_path(str(_require_dir(turn.java_home, "java home")), AccessMode.READ)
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
    """Env the child PROCESS needs but a shell subprocess must NEVER see (secrets + runtime wiring).

    The counterpart to :func:`centaur.sandbox.buildenv.resolve_shell_env`: secrets (model key, the
    proxy token), the parent↔child file contract (``CENTAUR_TURN_*``), and
    interpreter/runtime knobs. Kept in its own set so the shell path (which gets only
    ``shell_safe``) can never leak one — the boundary is structural, not a convention to remember.
    """
    env = {
        "HOME": "/var/empty",
        # venv bin + the real git/uv dirs + developer usr/bin + system; see _child_path for why.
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
    # Full proxy env (routing + NONO_PROXY_TOKEN). The routing vars are ALSO in shell_safe; the
    # TOKEN is a secret and belongs ONLY here. setdefault so shell_safe (merged first) wins ties.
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
) -> dict[str, str]:
    """``resolve_shell_env`` for ``turn`` (its deps root / JDK) plus what the runner staged."""
    return resolve_shell_env(
        scratch,
        proxy,
        deps_root=turn.deps_root,
        java_home=turn.java_home,
        maven_settings=maven_settings,
        staged_configs=staged_configs,
        package_indexes=turn.package_indexes,
    )


def _child_env(
    turn: AgentTurn,
    scratch: Path,
    proxy: ProxyHandle,
    *,
    maven_settings: Path | None = None,
    staged_configs: Sequence[tuple[str, Path]] = (),
) -> list[tuple[str, str]]:
    """The child PROCESS env: ``shell_safe`` (also handed to the Coder shell) ∪ ``confined``.

    ``shell_safe`` is merged FIRST so its routing/CA/TMPDIR values are authoritative; ``confined``
    fills in the secrets + runtime wiring (and, via proxy ``setdefault``, the proxy token the shell
    set omits). ``maven_settings``/``staged_configs`` are the scratch files the runner staged.
    """
    env = _turn_shell_env(
        turn,
        scratch,
        proxy,
        maven_settings=maven_settings,
        staged_configs=staged_configs,
    )
    for key, value in _confined_env(turn, scratch, proxy).items():
        env.setdefault(key, value)
    return list(env.items())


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

    Build credentials (Maven/npm/pip) are NOT handled here: the parent STAGES them into per-turn
    scratch config files by :meth:`run` (see ``buildenv``), the same posture for every ecosystem
    (Maven keeps only plaintext credentials; encrypted/interpolated ones are stripped). The sandbox
    can read those files; the egress allow-list is what bounds any credential in them. There is
    deliberately no reverse-proxy credential route: a route forces its upstream host into L7
    filtering, which makes nono refuse every CONNECT to that host, breaking any other toolchain
    (pip/uv/git) that shares it — e.g. one artifact host serving both Maven and PyPI.

    The planner and implement tools build SEPARATE runners (tight ``plan`` profile vs. the broader
    ``implement`` profile), so the planner's proxy is never widened by implement's policy. Children
    stay filesystem-confined to their granted roots and hold only the model key in env
    (git creds stay in the parent) regardless of egress.
    """

    def __init__(
        self,
        *allowed_hosts: str,
        policy: ResolvedSandboxPolicy | None = None,
    ) -> None:
        self._start(allowed_hosts, policy)

    def _start(
        self,
        allowed_hosts: Sequence[str],
        policy: ResolvedSandboxPolicy | None,
    ) -> None:
        if not is_supported():
            raise SandboxError("nono sandbox is not supported on this platform")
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
        # nono's allowed_hosts proxy uses CONNECT tunneling (not TLS interception): the child does
        # real end-to-end TLS to each listed host, verified with the system CA bundle. Hosts are
        # matched exactly (leading-``*.`` wildcard supported). allow_all opens egress entirely (the
        # policy escape hatch); otherwise only the explicit host list is reachable.
        config = (
            ProxyConfig(allow_all_hosts=True) if allow_all else ProxyConfig(allowed_hosts=hosts)
        )
        self._proxy: ProxyHandle = start_proxy(config)

    @property
    def policy(self) -> ResolvedSandboxPolicy:
        """The resolved sandbox policy this runner enforces (for prompt rendering + toollog)."""
        return self._policy

    def run(self, turn: AgentTurn, payload: Mapping[str, Any], *, scratch: Path) -> AgentTurnResult:
        """Run one agent turn. ``payload`` is serialized in; the result JSON is parsed out.

        ``scratch`` is a caller-owned writable directory (outside every read root) holding the
        input, result, and progress files. The caller may tail the progress file while this blocks.

        Before the payload is written, the turn's build config is staged into scratch (0600): for a
        Maven build with a deps root, the ``settings.xml`` (nono proxies + host sections, plaintext
        server credentials kept, encrypted/interpolated ones stripped); plus copies of the located
        host npm/pip config. Those files are the ONLY place the proxy token / reused build
        credentials land — never the payload or a shell env value.
        """
        scratch = scratch.resolve()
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
        )
        job = {**dict(payload), "_shell_env": shell_env}
        (scratch / "input.json").write_text(json.dumps(job), encoding="utf-8")
        (scratch / "progress.ndjson").touch()

        caps = _build_capabilities(turn, scratch, self._proxy, self._loopback_ports)
        env = _child_env(
            turn,
            scratch,
            self._proxy,
            maven_settings=maven_settings,
            staged_configs=staged,
        )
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
        self._proxy.shutdown()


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
