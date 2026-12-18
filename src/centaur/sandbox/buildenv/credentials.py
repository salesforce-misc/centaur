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
from urllib.parse import unquote, urlsplit, urlunsplit

if TYPE_CHECKING:
    from centaur.config import ResolvedSandboxPolicy

logger = logging.getLogger(__name__)

CredentialKind = Literal["basic", "bearer"]

# npm auth keys: dropped from the staged .npmrc whether scoped (``//host/path/:key``) or not.
_NPM_AUTH_KEYS: frozenset[str] = frozenset({"_authToken", "_auth", "username", "_password"})
_PIP_INDEX_KEYS: tuple[str, ...] = ("index-url", "extra-index-url")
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


def strip_userinfo(url: str) -> str:
    """``url`` without any ``user:password@`` in its authority; everything else unchanged."""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def _index_route(url: str, ecosystem: str) -> CredentialRoute | None:
    """A basic route from an index URL's userinfo, scoped to the repository root, or ``None``.

    The repository root is the URL path without a trailing ``/`` and ``/simple``, so package file
    URLs on the same repository fall inside the route.
    """
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return None
    userinfo, _, host = parts.netloc.rpartition("@")
    user, _, password = userinfo.partition(":")
    if not host:
        return None
    prefix = parts.path.rstrip("/").removesuffix("/simple").rstrip("/")
    value = _basic(unquote(user), unquote(password))
    return CredentialRoute(ecosystem, host, prefix, "basic", value)


def parse_index_urls(urls: Iterable[str]) -> tuple[CredentialRoute, ...]:
    """Routes for the ``[buildenv]`` ``pypi_index`` / ``pypi_extra_indexes`` URLs with userinfo."""
    return tuple(r for url in urls if (r := _index_route(url, "pip")) is not None)


def parse_npmrc(text: str) -> tuple[tuple[CredentialRoute, ...], str]:
    """Routes from an ``.npmrc`` and the same text without auth lines or URL userinfo.

    ``//<host><path>/:_authToken`` is bearer; ``:_auth`` is basic as given; ``:username`` plus
    ``:_password`` (base64) is basic of ``user:password``. An unscoped or ``${...}``-interpolated
    auth value yields no route and a warning naming the host, never the value.
    """
    kept: list[str] = []
    tokens: dict[str, tuple[CredentialKind, str]] = {}
    users: dict[str, str] = {}
    passwords: dict[str, str] = {}
    order: list[str] = []
    for line in text.splitlines():
        key, sep, raw = line.partition("=")
        key, value = key.strip(), raw.strip()
        scope, colon, name = key.rpartition(":")
        auth_name = name if colon and scope.startswith("//") else key
        if not sep or auth_name not in _NPM_AUTH_KEYS:
            if sep and value.startswith(("http://", "https://")):
                line = f"{key}={strip_userinfo(value)}"
            kept.append(line)
            continue
        if not (colon and scope.startswith("//")):
            logger.warning("dropping unscoped npm %s: only host-scoped credentials are routed", key)
            continue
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
    clean = "\n".join(kept)
    return tuple(routes), clean + "\n" if clean else ""


def parse_pip_conf(text: str) -> tuple[tuple[CredentialRoute, ...], str]:
    """Routes from ``index-url`` / ``extra-index-url`` userinfo and the text without userinfo.

    Every section is read. Each route is basic of the unquoted ``user:password`` and scoped to
    the repository root (see :func:`_index_route`).
    """
    parser = configparser.RawConfigParser()
    try:
        parser.read_string(text)
    except configparser.Error as exc:
        logger.warning("ignoring unparseable pip config: %s", type(exc).__name__)
        return (), ""
    routes: list[CredentialRoute] = []
    for section in parser.sections():
        for key in _PIP_INDEX_KEYS:
            if not parser.has_option(section, key):
                continue
            urls = parser.get(section, key).split()
            for url in urls:
                route = _index_route(url, "pip")
                if route is not None:
                    routes.append(route)
            parser.set(section, key, "\n".join(strip_userinfo(url) for url in urls))
    out = io.StringIO()
    parser.write(out)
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
    """Basic routes for each plaintext ``<server>`` whose id names a mirror or repository URL.

    URLs come from ``mirrors/mirror`` and each profile's ``repositories/repository`` and
    ``pluginRepositories/pluginRepository``. A server with an encrypted (``{...}``) or
    interpolated (``${...}``) username or password, or a ``privateKey``, is dropped with a
    value-free warning; a server with no matching URL yields no route.
    """
    urls: dict[str, list[str]] = {}

    def collect(entries: Iterable[ET.Element]) -> None:
        for entry in entries:
            sid, url = (_text(entry, "id") or "").strip(), (_text(entry, "url") or "").strip()
            if sid and url:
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
    for servers in _children(root, "servers"):
        for server in _children(servers, "server"):
            sid = (_text(server, "id") or "").strip()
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
                parts = urlsplit(url)
                host = parts.netloc.rpartition("@")[2]
                if host:
                    value = _basic(user or "", password or "")
                    routes.append(
                        CredentialRoute("maven", host, parts.path.rstrip("/"), "basic", value)
                    )
    return tuple(routes)


def _hostname(host: str) -> str:
    """``host`` without a port (``host`` may be ``name:port``)."""
    return urlsplit(f"//{host}").hostname or host


def routes_for(
    routes: Sequence[CredentialRoute],
    policy: ResolvedSandboxPolicy,
    derived_hosts: tuple[str, ...],
) -> tuple[CredentialRoute, ...]:
    """The routes whose host ``policy`` permits; each dropped host is logged without its value."""
    kept: list[CredentialRoute] = []
    for route in routes:
        if policy.permits(_hostname(route.host), derived_hosts):
            kept.append(route)
        else:
            logger.warning(
                "dropping %s credential route for %s%s: host is not in the egress allow-list",
                route.ecosystem,
                route.host,
                route.path_prefix,
            )
    return tuple(kept)
