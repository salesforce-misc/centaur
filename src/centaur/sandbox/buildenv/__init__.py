"""The parent-side build env for implement/verify turns (deterministic code, real host ``$HOME``).

Implement/verify turns get a build env (:func:`prepare_build_env`, parent side):

* a persistent, centaur-owned per-repo cache ``<state>/__deps__/<repo_key>`` granted read-write,
  with every ecosystem's cache env var (``_DEPS_ENV``, Maven's ``-Dmaven.repo.local``) ALWAYS
  pointed into it; no turn can write another repo's cache or ``__deps__`` itself;
* the developer's host build config REUSED only when present and only for the worktree's
  ecosystems (:func:`worktree_ecosystems`: ``package.json`` for npm, ``pyproject.toml`` /
  ``requirements*.txt`` / ``setup.py`` / ``setup.cfg`` / ``uv.lock`` for pip, a root
  ``pom.xml`` for Maven). Deterministic parent code writes a CREDENTIAL-FREE copy into per-turn
  scratch (mode 0600): ``.npmrc`` without auth lines, ``pip.conf`` without URL userinfo and
  ``settings.xml`` without ``<servers>``, merged for Maven with the nono ``<proxies>`` block only
  the runner can write. The credentials themselves become nono credential routes
  (:func:`prepare_build_credentials`, before the runner starts its proxy): the proxy TLS-intercepts
  the registry host and adds the credential to GET/HEAD requests under the registry path, so the
  turn never sees it and writes (publish, deploy) get none;
* the JDK the pom targets (``java_home -v N``) granted read-only as ``JAVA_HOME``. The runner
  builds the PKCS12 truststore (system roots plus the intercept CA) in a parent-owned dir.

One module per concern: ``caches`` (``__deps__`` redirects), ``indexes`` (Python, npm/Corepack, Go),
``hostconfig`` (npm/pip host config), ``maven`` (``settings.xml`` + ``MAVEN_ARGS``) and ``java``
(JDK, pom release, truststore). This package
orchestrates them: :func:`prepare_build_env` resolves a turn's :class:`BuildEnv` and
:func:`resolve_shell_env` assembles the shell-safe env.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from centaur.sandbox.buildenv._paths import BuildEnvError, _require_spacefree
from centaur.sandbox.buildenv.caches import _cache_env, ensure_deps_root
from centaur.sandbox.buildenv.credentials import (
    CredentialRoute,
    distinct_routes,
    parse_index_urls,
    parse_maven_servers,
    routes_for,
)
from centaur.sandbox.buildenv.hostconfig import (
    _HOST_CONFIGS,
    HOST_CONFIG_PARSERS,
    _host_config_env,
    locate_host_config,
    worktree_ecosystems,
)
from centaur.sandbox.buildenv.indexes import (
    PackageIndexes,
    _go_proxy_env,
    _go_proxy_url,
    _npm_registry_env,
    _pip_index_env,
    _uv_env,
)
from centaur.sandbox.buildenv.java import _truststore_flags, pom_java_release
from centaur.sandbox.buildenv.maven import _MAVEN_HOST_SETTINGS, _maven_args
from centaur.sandbox.host import HostProfile, host_profile

if TYPE_CHECKING:
    from nono_py import ProxyHandle

    from centaur.config import ResolvedSandboxPolicy, Settings

logger = logging.getLogger(__name__)

__all__ = [
    "BuildEnv",
    "BuildEnvError",
    "PackageIndexes",
    "ensure_deps_root",
    "prepare_build_env",
    "resolve_shell_env",
]

# The shell needs the CONNECT routing URLs, including nono's local session token.
# Do not forward NONO_PROXY_TOKEN separately or export arbitrary proxy environment entries.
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
    truststore: Path | None = None,
    ca_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The SINGLE source of the ``shell_safe`` env for build and test commands.

    Resolved once in the parent and used two ways (no drift): set on the child PROCESS by the
    runner's ``_child_env``, and handed across the sandbox boundary (payload ``_shell_env`` key) so
    the Coder's inner Shell can be given the SAME vars — the harness ``LocalWorkspaceBackend``
    inherits only ``PATH``/``HOME``/locale, so everything a build needs must be forwarded
    explicitly.

    Proxy URLs can contain nono's local session token. The separate ``NONO_PROXY_TOKEN``
    variable and model key stay in the runner's ``_confined_env``.

    The set:
    * ``TMPDIR`` = the sandbox scratch dir, so ``uv``/``pip`` write temp files under a granted root.
    * CA bundle (``SSL_CERT_FILE``/``REQUESTS_CA_BUNDLE``) so TLS verifies against the system roots,
      pointing at the RESOLVED bundle (the granted target, not a symlink such as
      ``/etc/ssl/cert.pem``). ``REQUESTS_CA_BUNDLE`` covers ``requests``/``pip``. ``ca_env`` (the
      runner's copy of the proxy's bundle of system roots plus the intercept CA) overrides these
      and adds ``NODE_EXTRA_CA_CERTS``, ``CURL_CA_BUNDLE`` and ``GIT_SSL_CAINFO``.
    * the host profile's env (e.g. macOS's ``DEVELOPER_DIR``, so the ``/usr/bin`` libxcselect
      shims re-exec the real tool; rustup's ``RUSTUP_HOME``).
    * proxy ROUTING vars (see ``_PROXY_ROUTING_VARS``) so network egress goes through the proxy.
    * with ``deps_root``: every ``_DEPS_ENV`` cache var under it, ``GOFLAGS=-modcacherw``, and
      ``MAVEN_ARGS`` (``-Dmaven.repo.local``, the file-lock flag, the ``truststore`` flags when
      given, and ``-s <maven_settings>`` when given). ``JAVA_TOOL_OPTIONS`` carries the truststore
      and sets ``java.io.tmpdir`` to scratch for Maven builds.
      No ``-Dsettings.security`` / master key is ever staged. ``PIP_USE_DEPRECATED=legacy-certs``
      makes pip verify against the CA bundle (its macOS default rejects nono's minted leaf).
    * with ``deps_root``: the Python index env from ``package_indexes`` (``[buildenv]``), when set.
      ``UV_DEFAULT_INDEX``/``UV_INDEX`` steer uv (which ignores pip.conf); ``PIP_INDEX_URL`` is set
      only when no host ``pip.conf`` was staged (a reused pip.conf keeps its own index, env would
      override config) and ``PIP_EXTRA_INDEX_URL`` is additive. Unset => the tools' public default
      (pypi.org). URL userinfo is never carried. ``UV_PYTHON_DOWNLOADS=never`` stops uv reaching
      github.com for a managed interpreter: it uses a host Python or fails loudly, the
      host-provided-toolchain rule the JDK follows.
    * with ``deps_root``: ``npm_config_registry`` and ``COREPACK_NPM_REGISTRY`` point at
      ``[buildenv].npm_registry`` when set. A staged ``.npmrc`` still supplies scope mappings.
      Lockfile ``resolved`` URLs are not rewritten. ``[buildenv].go_proxy`` sets ``GOPROXY`` to a
      single module proxy when configured. All three variables exclude URL userinfo.
    * ``JAVA_HOME`` when ``java_home`` is given; the override var of each staged host config
      (``NPM_CONFIG_USERCONFIG``/``PIP_CONFIG_FILE``) pointing at its scratch copy.

    Maven receives the same proxy token via its generated settings file. Host registry credentials
    stay in the parent. Every path injected into ``MAVEN_ARGS``/``JAVA_TOOL_OPTIONS`` is checked
    space-free (:func:`_require_spacefree`): those launchers split on whitespace with no quoting,
    so a spaced path would truncate; we fail loudly instead.
    """
    env: dict[str, str] = {"TMPDIR": str(scratch)}
    host = profile or host_profile()
    if host.ca_bundle is not None:
        env["SSL_CERT_FILE"] = str(host.ca_bundle)
        env["REQUESTS_CA_BUNDLE"] = str(host.ca_bundle)
    env.update(ca_env or {})
    env.update(host.env)
    for key, value in proxy.env_vars().items():
        if key in _PROXY_ROUTING_VARS:
            env[key] = value
    indexes = package_indexes or PackageIndexes()
    if deps_root is not None:
        env.update(_cache_env(deps_root))
        env.update(_uv_env(indexes))
        env.update(_npm_registry_env(indexes))
        env.update(_go_proxy_env(indexes))
        # pip's default truststore on macOS rejects nono's minted leaf certificates; legacy-certs
        # makes pip verify against the CA bundle above (on Linux it changes nothing else).
        env["PIP_USE_DEPRECATED"] = "legacy-certs"
        trust = _truststore_flags(truststore)
        java_options = trust.copy()
        if maven_settings is not None:
            # The JVM can ignore TMPDIR. Resolver needs a writable temp file to verify checksums.
            tmpdir = _require_spacefree(scratch, "Maven scratch")
            java_options.append(f"-Djava.io.tmpdir={tmpdir}")
        if java_options:
            env["JAVA_TOOL_OPTIONS"] = " ".join(java_options)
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


def _locate_host_configs(ecosystems: frozenset[str]) -> tuple[tuple[str, Path], ...]:
    """The located host npm/pip configs whose ecosystem is in ``ecosystems``."""
    found: list[tuple[str, Path]] = []
    for eco, var, defaults, _name in _HOST_CONFIGS:
        if eco in ecosystems:
            path = locate_host_config(var, defaults)
            if path is not None:
                found.append((eco, path))
    return tuple(found)


def host_credential_routes(
    settings: Settings, ecosystems: frozenset[str]
) -> tuple[CredentialRoute, ...]:
    """Every credential route in the located host configs of ``ecosystems`` and ``[buildenv]``.

    Not yet filtered by any egress allow-list (see :func:`prepare_build_credentials`). An
    unreadable or unparseable host config contributes no route.
    """
    routes: list[CredentialRoute] = []
    for eco, path in _locate_host_configs(ecosystems):
        try:
            found, _clean = HOST_CONFIG_PARSERS[eco](path.read_text())
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("could not read host %s config %s: %s", eco, path, exc)
            continue
        routes.extend(found)
    if "maven" in ecosystems:
        maven = locate_host_config(None, _MAVEN_HOST_SETTINGS)
        if maven is not None:
            try:
                routes.extend(parse_maven_servers(ET.parse(maven).getroot()))
            except (OSError, ET.ParseError) as exc:
                logger.warning("ignoring unparseable host Maven settings %s: %s", maven, exc)
    be = settings.buildenv
    indexes = [be.pypi_index] if be.pypi_index else []
    routes.extend(parse_index_urls([*indexes, *be.pypi_extra_indexes]))
    if be.npm_registry:
        for registry in parse_index_urls([be.npm_registry], ecosystem="npm"):
            # The configured default takes precedence over .npmrc at the same host and path.
            routes = [
                r for r in routes if r.ecosystem != "npm" or r.destination != registry.destination
            ]
            routes.append(registry)
    if be.go_proxy is not None:
        _go_proxy_url(be.go_proxy)  # Reject proxy lists before parsing or reporting a route.
        routes.extend(parse_index_urls([be.go_proxy], ecosystem="go"))
    return distinct_routes(routes)


def prepare_build_credentials(
    settings: Settings, worktree: Path, policy: ResolvedSandboxPolicy
) -> tuple[CredentialRoute, ...]:
    """The credential routes for a runner on ``worktree`` (parent only, before the proxy starts).

    Host configs are gated on :func:`worktree_ecosystems`, parsed into routes, joined with the
    ``[buildenv]`` index userinfo and kept only for hosts ``policy`` permits (model hosts
    included). The values reach nono through parent-only files the runner writes.
    """
    routes = host_credential_routes(settings, worktree_ecosystems(worktree))
    return routes_for(routes, policy, settings.model_hosts)


def prepare_build_env(settings: Settings, worktree: Path, repo_key: str) -> BuildEnv:
    """Resolve a turn's build env in the parent (deterministic code, real host ``$HOME``).

    Ensures the repo's own cache ``settings.deps_dir/<repo_key>``; takes the Java release from the
    root pom (``pom_java_release``: ``maven.compiler.release``, else ``target``, else ``source``),
    the sole JDK-selection source, and locates a matching JDK. Host config is gated on the
    worktree's ecosystems (:func:`worktree_ecosystems`): a Maven build (root ``pom.xml``) locates
    host ``~/.m2/settings.xml``; npm and pip configs are located only for an npm or pip worktree.
    Each host item is presence-gated: absent means ``None``/empty, never an empty or broken entry.
    The JDK truststore is built by the runner, which holds the intercept CA.
    """
    deps_root = ensure_deps_root(settings.deps_dir, repo_key)
    ecosystems = worktree_ecosystems(worktree)
    maven_build = "maven" in ecosystems
    release = pom_java_release(worktree)
    java_home = _java_home(release)
    host_maven = locate_host_config(None, _MAVEN_HOST_SETTINGS) if maven_build else None
    be = settings.buildenv
    return BuildEnv(
        deps_root=deps_root,
        java_home=java_home,
        maven_build=maven_build,
        host_maven_settings=host_maven,
        host_configs=_locate_host_configs(ecosystems),
        package_indexes=PackageIndexes(
            pypi_index=be.pypi_index,
            pypi_extra_indexes=tuple(be.pypi_extra_indexes),
            npm_registry=be.npm_registry,
            go_proxy=be.go_proxy,
        ),
    )
