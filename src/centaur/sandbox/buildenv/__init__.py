"""The parent-side build env for implement/verify turns (deterministic code, real host ``$HOME``).

Implement/verify turns get a build env (:func:`prepare_build_env`, parent side):

* a persistent, centaur-owned ``<state>/__deps__`` granted read-write, with every ecosystem's cache
  env var (``_DEPS_ENV``, Maven's ``-Dmaven.repo.local``) ALWAYS pointed into it;
* the developer's host build config REUSED only when present (``~/.m2/settings.xml`` servers/
  mirrors, ``.npmrc``, ``pip.conf``): deterministic parent code copies it into per-turn scratch
  (mode 0600), merged for Maven with the nono ``<proxies>`` block only the runner can write. The
  sandbox can read these copies; the egress allow-list is what bounds any credential in them, the
  same posture for every ecosystem. Maven's ``settings.xml`` keeps PLAINTEXT server credentials as
  written and STRIPS any encrypted (``{...}``) or ``${...}``-interpolated one (fail-closed, warned):
  supporting encrypted would mean staging the ``settings-security.xml`` master key into the sandbox
  (a far larger exposure), and interpolation can't resolve in the child — so encrypted/`${}` Maven
  auth is a deliberate gap. Maven reaches the repository over the normal CONNECT egress proxy, like
  pip/uv/git. There is deliberately no reverse-proxy credential route: it would force the
  repository's host into L7 filtering and so break every other toolchain sharing it;
* the JDK the pom targets (``java_home -v N``) granted read-only as ``JAVA_HOME``, plus a PKCS12
  truststore of the system CA roots built once under ``__deps__/truststore`` (delete it to refresh
  after a CA-bundle rotation).

One module per concern: ``caches`` (``__deps__`` redirects), ``indexes`` (configurable PyPI/npm/uv),
``hostconfig`` (npm/pip host config), ``maven`` (``settings.xml`` + ``MAVEN_ARGS``) and ``java``
(JDK, pom release, truststore). This package
orchestrates them: :func:`prepare_build_env` resolves a turn's :class:`BuildEnv` and
:func:`resolve_shell_env` assembles the shell-safe env.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from centaur.sandbox.buildenv._paths import BuildEnvError
from centaur.sandbox.buildenv.caches import _cache_env, ensure_deps_root
from centaur.sandbox.buildenv.hostconfig import (
    _HOST_CONFIGS,
    _host_config_env,
    locate_host_config,
)
from centaur.sandbox.buildenv.indexes import (
    PackageIndexes,
    _npm_registry_env,
    _pip_index_env,
    _uv_env,
)
from centaur.sandbox.buildenv.java import (
    _truststore_flags,
    ensure_jdk_truststore,
    pom_java_release,
)
from centaur.sandbox.buildenv.maven import _MAVEN_HOST_SETTINGS, _maven_args
from centaur.sandbox.host import HostProfile, host_profile

if TYPE_CHECKING:
    from nono_py import ProxyHandle

    from centaur.config import Settings

__all__ = [
    "BuildEnv",
    "BuildEnvError",
    "PackageIndexes",
    "ensure_deps_root",
    "prepare_build_env",
    "resolve_shell_env",
]

# Proxy routing vars that are SAFE to hand to a model-controlled shell: the CONNECT routing config,
# NOT ``NONO_PROXY_TOKEN`` (a secret the proxy also returns from ``env_vars()``). Enumerated so the
# selection is explicit — a new proxy var is shell-safe only if added here on purpose.
_PROXY_ROUTING_VARS: frozenset[str] = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "NONO_NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "NODE_USE_ENV_PROXY",
    }
)


@dataclass(frozen=True)
class BuildEnv:
    """The parent-resolved build env for one implement/verify turn (absent items None/empty)."""

    deps_root: Path
    java_home: Path | None = None
    maven_build: bool = False
    host_maven_settings: Path | None = None
    host_configs: tuple[tuple[str, Path], ...] = ()
    package_indexes: PackageIndexes = field(default_factory=PackageIndexes)

    @property
    def host_config_reused(self) -> tuple[str, ...]:
        """Ecosystem NAMES whose host config is reused (for the toollog; never contents)."""
        maven = ("maven",) if self.maven_build and self.host_maven_settings is not None else ()
        return (*maven, *(eco for eco, _path in self.host_configs))


def resolve_shell_env(
    scratch: Path,
    proxy: ProxyHandle,
    *,
    deps_root: Path | None = None,
    java_home: Path | None = None,
    maven_settings: Path | None = None,
    staged_configs: Sequence[tuple[str, Path]] = (),
    package_indexes: PackageIndexes | None = None,
    profile: HostProfile | None = None,
) -> dict[str, str]:
    """The SINGLE source of the ``shell_safe`` env: non-secret execution config for build/test.

    Resolved once in the parent and used two ways (no drift): set on the child PROCESS by the
    runner's ``_child_env``, and handed across the sandbox boundary (payload ``_shell_env`` key) so
    the Coder's inner Shell can be given the SAME vars — the harness ``LocalWorkspaceBackend``
    inherits only ``PATH``/``HOME``/locale, so everything a build needs must be forwarded
    explicitly.

    Deliberately contains NO secret: the proxy token (``NONO_PROXY_TOKEN``) and the model key stay
    in the ``confined`` set (the runner's ``_confined_env``) that the shell path never sees. The
    split is by secrecy, not by "shell vs non-shell" — that is what makes a shell-command leak
    structurally impossible rather than a convention to remember.

    The set:
    * ``TMPDIR`` = the sandbox scratch dir, so ``uv``/``pip`` write temp files under a granted root.
    * CA bundle (``SSL_CERT_FILE``/``REQUESTS_CA_BUNDLE``) so TLS verifies against the system roots,
      pointing at the RESOLVED bundle (the granted target, not a symlink such as
      ``/etc/ssl/cert.pem``). ``REQUESTS_CA_BUNDLE`` covers ``requests``/``pip``.
    * the host profile's env (e.g. macOS's ``DEVELOPER_DIR``, so the ``/usr/bin`` libxcselect
      shims re-exec the real tool; rustup's ``RUSTUP_HOME``).
    * proxy ROUTING vars (see ``_PROXY_ROUTING_VARS``) so network egress goes through the proxy.
    * with ``deps_root``: every ``_DEPS_ENV`` cache var under it, ``GOFLAGS=-modcacherw``, and
      ``MAVEN_ARGS`` (``-Dmaven.repo.local``, the file-lock flag, the truststore flags when the p12
      exists, and ``-s <maven_settings>`` when given); ``JAVA_TOOL_OPTIONS`` carries the truststore.
      Only plaintext Maven credentials are supported, so no ``-Dsettings.security`` / master key is
      ever staged.
    * with ``deps_root``: the Python index env from ``package_indexes`` (``[buildenv]``), when set.
      ``UV_DEFAULT_INDEX``/``UV_INDEX`` steer uv (which ignores pip.conf); ``PIP_INDEX_URL`` is set
      only when no host ``pip.conf`` was staged (a reused pip.conf keeps its own index, env would
      override config) and ``PIP_EXTRA_INDEX_URL`` is additive. Unset => the tools' public default
      (pypi.org). ``UV_PYTHON_DOWNLOADS=never`` stops uv reaching github.com for a managed
      interpreter: it uses a host/cached Python or fails loudly, the host-provided-toolchain rule
      the JDK follows.
    * with ``deps_root``: ``npm_config_registry`` points npm's default registry at the configured
      ``[buildenv].npm_registry`` when set, else npm's public default (registry.npmjs.org). A staged
      ``.npmrc`` still supplies ``_auth`` and scope mappings. Lockfile ``resolved`` URLs are not
      rewritten.
    * ``JAVA_HOME`` when ``java_home`` is given; the override var of each staged host config
      (``NPM_CONFIG_USERCONFIG``/``PIP_CONFIG_FILE``) pointing at its scratch copy.

    Only paths are added — the proxy token and reused npm/pip credentials live in scratch files
    only. Every
    path injected into ``MAVEN_ARGS``/``JAVA_TOOL_OPTIONS`` is checked space-free (:func:`
    _require_spacefree`): those launchers split on whitespace with no quoting, so a spaced path
    would truncate; we fail loudly instead.
    """
    env: dict[str, str] = {"TMPDIR": str(scratch)}
    host = profile or host_profile()
    if host.ca_bundle is not None:
        env["SSL_CERT_FILE"] = str(host.ca_bundle)
        env["REQUESTS_CA_BUNDLE"] = str(host.ca_bundle)
    env.update(host.env)
    for key, value in proxy.env_vars().items():
        if key in _PROXY_ROUTING_VARS:
            env[key] = value
    indexes = package_indexes or PackageIndexes()
    if deps_root is not None:
        env.update(_cache_env(deps_root))
        env.update(_uv_env(indexes))
        env.update(_npm_registry_env(indexes))
        trust = _truststore_flags(deps_root)
        if trust:
            env["JAVA_TOOL_OPTIONS"] = " ".join(trust)
        env["MAVEN_ARGS"] = _maven_args(deps_root, trust, maven_settings)
    if java_home is not None:
        env["JAVA_HOME"] = str(java_home)
    overrides, staged_ecosystems = _host_config_env(staged_configs)
    env.update(overrides)
    # pip's index only on a build turn; the primary only when no host pip.conf was staged.
    if deps_root is not None:
        env.update(_pip_index_env(indexes, staged_ecosystems))
    return env


def _java_home(release: int | None) -> Path | None:
    """The host JDK for ``release`` (from the host profile's JDK lookups), or ``None``."""
    return host_profile().find_jdk(release)


def prepare_build_env(settings: Settings, worktree: Path) -> BuildEnv:
    """Resolve a turn's build env in the parent (deterministic code, real host ``$HOME``).

    Ensures ``settings.deps_dir``; takes the Java release from the root pom (``pom_java_release``:
    ``maven.compiler.release``, else ``target``, else ``source``) — the sole JDK-selection source;
    locates a matching JDK and (for a Java build) ensures the truststore; marks a Maven build (root
    ``pom.xml``) and locates host ``~/.m2/settings.xml`` for it; locates host npm/pip config. Each
    host item is presence-gated: absent means ``None``/empty, never an empty or broken entry.
    """
    deps_root = ensure_deps_root(settings.deps_dir)
    maven_build = (worktree / "pom.xml").is_file()
    release = pom_java_release(worktree)
    java_home = _java_home(release)
    if java_home is not None or maven_build:
        ensure_jdk_truststore(deps_root, java_home)
    host_maven = locate_host_config(None, _MAVEN_HOST_SETTINGS) if maven_build else None
    host_configs: list[tuple[str, Path]] = []
    for eco, var, defaults, _name in _HOST_CONFIGS:
        found = locate_host_config(var, defaults)
        if found is not None:
            host_configs.append((eco, found))
    be = settings.buildenv
    return BuildEnv(
        deps_root=deps_root,
        java_home=java_home,
        maven_build=maven_build,
        host_maven_settings=host_maven,
        host_configs=tuple(host_configs),
        package_indexes=PackageIndexes(
            pypi_index=be.pypi_index,
            pypi_extra_indexes=tuple(be.pypi_extra_indexes),
            npm_registry=be.npm_registry,
        ),
    )
