"""Host build credentials -> nono credential routes (parent only; no nono import, no I/O).

The parent parses the located host configs (``.npmrc``, ``pip.conf``, Maven ``settings.xml``) and
the ``[buildenv]`` index URLs into :class:`CredentialRoute` entries plus credential-free config
text. The runner turns each route into a nono ``RouteConfig`` on its registry host, scoped by
:func:`endpoint_rules` to GET and HEAD under the registry path prefix, so the proxy adds the
credential to downloads and the turn never sees it. Writes (publish, deploy) get no credential.
"""

from __future__ import annotations

import base64
import binascii
import configparser
import io
import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from urllib.parse import SplitResult, unquote, urlsplit, urlunsplit

from centaur.sandbox.buildenv._paths import BuildEnvError

if TYPE_CHECKING:
    from centaur.config import ResolvedSandboxPolicy

logger = logging.getLogger(__name__)

CredentialKind = Literal["basic", "bearer"]

# npm auth keys: dropped from the staged .npmrc whether scoped (``//host/path/:key``) or not.
_NPM_AUTH_KEYS: frozenset[str] = frozenset({"_authToken", "_auth", "username", "_password"})
# Rebuild the staged files from known options. Other fields can contain arbitrary secrets
# (including inline key material) or override the sandbox's own proxy and trust configuration.
_NPM_REGISTRY = re.compile(r"(?:@[\w.-]+:)?registry", re.IGNORECASE)
_NPM_FLAGS = frozenset(
    "always-auth audit bin-links engine-strict force fund ignore-scripts install-links "
    "legacy-peer-deps offline package-lock package-lock-only prefer-offline prefer-online "
    "progress save save-exact strict-peer-deps strict-ssl workspaces".split()
)
_PIP_OPTIONS = frozenset(
    "timeout retries trusted-host disable-pip-version-check no-cache-dir no-index no-deps "
    "prefer-binary only-binary no-binary require-hashes pre no-input no-build-isolation".split()
)
# A Maven-encrypted value is wrapped in unescaped curly braces, e.g. ``{COQLCE6DU6GtcS5P=}``.
_ENCRYPTED = re.compile(r"(?<!\\)\{.*?[^\\]\}", re.DOTALL)
# Any ``${...}`` interpolation expression (``${env.X}``, ``${user.home}``, etc.).
_INTERPOLATION = re.compile(r"\$\{[^}]*\}")


@dataclass(frozen=True)
class CredentialRoute:
    """One host credential: injected on GET/HEAD under ``path_prefix`` on ``host``.

    ``value`` is what follows ``Basic `` or ``Bearer `` in the ``Authorization`` header. It is
    hidden from ``repr`` and never part of :meth:`describe`.
    """

    ecosystem: str
    host: str
    path_prefix: str
    kind: CredentialKind
    value: str = field(repr=False)

    @property
    def destination(self) -> tuple[str, int, str]:
        """The proxy matches a host, HTTPS port and path, regardless of ecosystem."""
        authority = urlsplit(f"//{self.host}")
        port = authority.port if authority.port is not None else 443
        return authority.hostname or self.host, port, self.path_prefix.rstrip("/")

    def describe(self) -> dict[str, str]:
        """The route's identity (host, path prefix, ecosystem, kind), never its value."""
        return {
            "ecosystem": self.ecosystem,
            "host": self.host,
            "path_prefix": self.path_prefix,
            "kind": self.kind,
        }


def endpoint_rules(prefix: str) -> list[tuple[str, str]]:
    """nono endpoint rules for a route: GET and HEAD under ``prefix`` (``/**`` for the root)."""
    pattern = f"{prefix.rstrip('/')}/**"
    return [("GET", pattern), ("HEAD", pattern)]


def _basic(user: str, password: str) -> str:
    return base64.b64encode(f"{user}:{password}".encode()).decode()


def _registry_parts(url: str) -> SplitResult:
    """Validate before staging *or* describing a route. Never echo URLs in errors."""
    try:
        parts = urlsplit(url)
        _ = parts.port  # validate it here, before the authority can appear in diagnostics
    except ValueError:
        raise BuildEnvError("Invalid build registry URL") from None
    if (
        parts.scheme not in ("https", "http", "file")
        or (parts.scheme != "file" and not parts.hostname)
        or ("@" in parts.netloc and parts.scheme != "https")
        or "?" in url
        or "#" in url
        or "*" in parts.path
        or "\\" in url
        or _INTERPOLATION.search(url)
        or any(c.isspace() or not c.isprintable() for c in url)
    ):
        raise BuildEnvError(
            "Invalid build registry URL. Use a literal URL without wildcards, query or fragment "
            "and HTTPS for authenticated downloads."
        )
    return parts


def strip_userinfo(url: str) -> str:
    """Validate a registry URL and remove any credentials from the authority."""
    parts = _registry_parts(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def _index_route(url: str, ecosystem: str, *, find_links: bool = False) -> CredentialRoute | None:
    """A basic route from an index URL's userinfo, scoped to the repository root, or ``None``.

    Only pip indexes strip a trailing /simple so package files fall inside the route.
    Require a directory for find-links so a file URL cannot grant access to its parent.
    """
    parts = _registry_parts(url)
    if "@" not in parts.netloc:
        return None
    userinfo, _, host = parts.netloc.rpartition("@")
    user, _, password = userinfo.partition(":")
    if find_links and not parts.path.endswith("/"):
        raise BuildEnvError("Authenticated pip find-links requires a directory URL ending in /")
    prefix = parts.path.rstrip("/")
    if ecosystem == "pip" and not find_links:
        prefix = prefix.removesuffix("/simple").rstrip("/")
    value = _basic(unquote(user), unquote(password))
    return CredentialRoute(ecosystem, host, prefix, "basic", value)


def parse_index_urls(urls: Iterable[str], *, ecosystem: str = "pip") -> tuple[CredentialRoute, ...]:
    """Basic routes for configured registry URLs containing userinfo."""
    return tuple(r for url in urls if (r := _index_route(url, ecosystem)) is not None)


def parse_npmrc(text: str) -> tuple[tuple[CredentialRoute, ...], str]:
    """Routes from an ``.npmrc`` and a safe subset of its registry and build options.

    ``//<host><path>/:_authToken`` is bearer; ``:_auth`` is basic as given; ``:username`` plus
    ``:_password`` (base64) is basic of ``user:password``. An unscoped or ``${...}``-interpolated
    auth value yields no route and a warning naming the host, never the value.
    """
    kept: list[str] = []
    registries: list[str] = []
    tokens: dict[str, tuple[CredentialKind, str]] = {}
    users: dict[str, str] = {}
    passwords: dict[str, str] = {}
    order: list[str] = []
    for line in text.splitlines():
        key, sep, raw = line.partition("=")
        key, value = key.strip(), raw.strip()
        scope, colon, name = key.rpartition(":")
        auth_name = name if colon and scope.startswith("//") else key
        if not sep or not key or key.startswith(("#", ";")):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if _NPM_REGISTRY.fullmatch(key):
            registries.append(value)
            kept.append(f"{key}={strip_userinfo(value)}")
            continue
        if auth_name not in _NPM_AUTH_KEYS:
            if key in _NPM_FLAGS and value.lower() in ("true", "false"):
                kept.append(f"{key}={value}")
            elif auth_name in ("key", "cert", "keyfile", "certfile", "proxy", "https-proxy"):
                logger.warning("omitting host npm certificate, key or proxy setting")
            continue
        if not (colon and scope.startswith("//")):
            logger.warning("dropping unscoped npm %s: only host-scoped credentials are routed", key)
            continue
        # Scopes appear in both logs and preflight. Validate them before either can occur.
        if _registry_parts(f"https:{scope}").username is not None:
            raise BuildEnvError("Invalid npm credential scope")
        if "${" in value:
            logger.warning("dropping interpolated npm %s for %s: not supported", name, scope)
            continue
        if scope not in order:
            order.append(scope)
        if name == "_authToken":
            tokens[scope] = ("bearer", value)
        elif name == "_auth":
            tokens[scope] = ("basic", value)
        elif name == "username":
            users[scope] = value
        else:
            passwords[scope] = value
    routes: list[CredentialRoute] = []
    for scope in order:
        host, _, path = scope[2:].partition("/")
        prefix = f"/{path}".rstrip("/")
        if scope in tokens:
            kind, value = tokens[scope]
        elif scope in users and scope in passwords:
            try:
                password = base64.b64decode(passwords[scope], validate=True).decode()
            except (binascii.Error, UnicodeDecodeError):
                logger.warning("dropping npm credential for %s: _password is not base64", scope)
                continue
            kind, value = "basic", _basic(users[scope], password)
        else:
            logger.warning("dropping incomplete npm username/_password for %s", scope)
            continue
        if host:
            routes.append(CredentialRoute("npm", host, prefix, kind, value))
    # Prefer explicit scoped credentials to those embedded in a registry URL.
    scopes = {r.destination for r in routes}
    routes.extend(
        r for r in parse_index_urls(registries, ecosystem="npm") if r.destination not in scopes
    )
    clean = "\n".join(kept)
    return tuple(routes), clean + "\n" if clean else ""


class _PipConfig(configparser.RawConfigParser):
    """Normalize aliases before duplicate detection and credential extraction."""

    def optionxform(self, optionstr: str) -> str:
        return optionstr.lower().replace("_", "-").removeprefix("--")


def parse_pip_conf(text: str) -> tuple[tuple[CredentialRoute, ...], str]:
    """Separate index and find-links credentials from supported pip options.

    Normalize option names like pip before processing them. Build a fresh parser to avoid
    copying host proxies, arbitrary values, comments or unprocessed DEFAULT values.
    """
    parser = _PipConfig(inline_comment_prefixes=("#", ";"))
    try:
        parser.read_string(text)
    except configparser.DuplicateOptionError:
        raise BuildEnvError("Duplicate pip option. Keep one spelling per section.") from None
    except configparser.Error as exc:
        logger.warning("ignoring unparseable pip config: %s", type(exc).__name__)
        return (), ""
    staged = configparser.RawConfigParser()
    routes: list[CredentialRoute] = []
    for section in parser.sections():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", section):
            raise BuildEnvError("Invalid pip configuration section")
        staged.add_section(section)
        for key, value in parser.items(section):
            if key == "proxy":
                logger.warning("omitting host pip proxy in favor of the sandbox proxy")
                continue
            if key in _PIP_OPTIONS and re.fullmatch(r"[\w\s.,:*+-]+", value):
                staged.set(section, key, value)
                continue
            if key not in ("index-url", "extra-index-url", "find-links"):
                continue
            clean: list[str] = []
            for url in value.split():
                if key == "find-links" and "://" not in url and "@" not in url:
                    clean.append(url)  # local directory or file
                    continue
                route = _index_route(url, "pip", find_links=key == "find-links")
                if route is not None:
                    routes.append(route)
                clean.append(strip_userinfo(url))
            staged.set(section, key, "\n".join(clean))
    out = io.StringIO()
    staged.write(out)
    return tuple(routes), out.getvalue()


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _is_plaintext(value: str | None) -> bool:
    """True when ``value`` is a usable plaintext credential (no ``{...}`` cipher, no ``${...}``)."""
    if not value:
        return False
    return not _ENCRYPTED.search(value) and not _INTERPOLATION.search(value)


def _children(element: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in element if isinstance(c.tag, str) and _local_name(c.tag) == name]


def _text(element: ET.Element, name: str) -> str | None:
    found = _children(element, name)
    return found[0].text if found else None


def parse_maven_servers(root: ET.Element) -> tuple[CredentialRoute, ...]:
    """Basic routes for matching plaintext servers or credentials in a repository URL.

    URLs come from ``mirrors/mirror`` and each profile's ``repositories/repository`` and
    ``pluginRepositories/pluginRepository``. A server with an encrypted (``{...}``) or
    interpolated (``${...}``) username or password, or a ``privateKey``, is dropped with a
    value-free warning; a server with no matching URL yields no route. A repository and a
    plugin repository using the same URL and credential share a single route.
    """
    urls: dict[str, list[str]] = {}

    def collect(entries: Iterable[ET.Element]) -> None:
        for entry in entries:
            sid, url = (_text(entry, "id") or "").strip(), (_text(entry, "url") or "").strip()
            if url:
                urls.setdefault(sid, []).append(url)

    for mirrors in _children(root, "mirrors"):
        collect(_children(mirrors, "mirror"))
    for profiles in _children(root, "profiles"):
        for profile in _children(profiles, "profile"):
            for group, item in (
                ("repositories", "repository"),
                ("pluginRepositories", "pluginRepository"),
            ):
                for repos in _children(profile, group):
                    collect(_children(repos, item))

    routes: list[CredentialRoute] = []
    server_ids: set[str] = set()
    for servers in _children(root, "servers"):
        for server in _children(servers, "server"):
            sid = (_text(server, "id") or "").strip()
            if not sid:
                continue
            server_ids.add(sid)
            user, password = _text(server, "username"), _text(server, "password")
            if user is None and password is None:
                continue
            if not (_is_plaintext(user) and _is_plaintext(password)) or _children(
                server, "privateKey"
            ):
                logger.warning(
                    "withholding Maven credential for server %r: only plaintext username and "
                    "password are supported (encrypted {...} / ${...} interpolation / privateKey "
                    "are not), so auth for that repository will fail in the sandbox",
                    sid,
                )
                continue
            for url in urls.get(sid, ()):
                parts = _registry_parts(url)
                host = parts.netloc.rpartition("@")[2]
                if host:
                    value = _basic(user or "", password or "")
                    routes.append(
                        CredentialRoute("maven", host, parts.path.rstrip("/"), "basic", value)
                    )
    # An explicit server always wins over an embedded credential for the same repository.
    for sid, entries in urls.items():
        if sid not in server_ids:
            routes.extend(parse_index_urls(entries, ecosystem="maven"))

    return distinct_routes(routes)


def distinct_routes(routes: Iterable[CredentialRoute]) -> tuple[CredentialRoute, ...]:
    """Collapse identical proxy rules. Check conflicts only for allowed hosts in routes_for."""
    unique: dict[tuple[tuple[str, int, str], CredentialKind, str], CredentialRoute] = {}
    for route in routes:
        unique.setdefault((route.destination, route.kind, route.value), route)
    return tuple(unique.values())


def routes_for(
    routes: Sequence[CredentialRoute],
    policy: ResolvedSandboxPolicy,
    derived_hosts: tuple[str, ...],
) -> tuple[CredentialRoute, ...]:
    """Keep one credential per allowed destination. Never choose between conflicting values."""
    kept: dict[tuple[str, int, str], CredentialRoute] = {}
    for route in routes:
        key = route.destination
        if not policy.permits(key[0], derived_hosts):
            logger.warning(
                "dropping %s credential route for %s%s: host is not in the egress allow-list",
                route.ecosystem,
                route.host,
                route.path_prefix,
            )
            continue
        previous = kept.setdefault(key, route)
        if previous.kind != route.kind or previous.value != route.value:
            raise BuildEnvError(
                f"Conflicting build credentials for {route.host}{route.path_prefix or '/'}"
            )
    return tuple(kept.values())
