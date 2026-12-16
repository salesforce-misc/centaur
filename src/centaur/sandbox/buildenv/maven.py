"""Maven: the scratch ``settings.xml`` (host sections + nono proxies) and ``MAVEN_ARGS``.

Credential posture (uniform with npm/pip): the host ``settings.xml`` is copied into per-turn scratch
with each ``<server>``'s PLAINTEXT credentials kept exactly as written. The sandbox can read the
copy; the egress allow-list is the containment, the same posture as the copied npm/pip configs.

Only plaintext credentials are supported. A ``<server>`` whose ``password`` is Maven-encrypted
(``{...}``) or uses ``${...}`` interpolation is staged with its credentials STRIPPED (fail-closed,
with a warning): encrypted support would require staging ``~/.m2/settings-security.xml`` (the master
key that decrypts every ``{...}`` the developer has) into the sandbox, a materially larger secret
exposure than a single plaintext repo credential, and interpolation can't be resolved in the child
(``inherit_env=False``, ``HOME=/var/empty``). Both are a small subset in practice; encrypted/`${}`
Maven auth is a deliberate, documented gap for now. We do NOT pre-resolve a value into the XML:
Maven trims ``<password>`` text and interpolates ``${...}`` on read, which would corrupt an exotic
plaintext value, so plaintext is passed through untouched and left to Maven as-is.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from centaur.sandbox.buildenv._paths import _require_spacefree
from centaur.sandbox.buildenv.hostconfig import _write_private

if TYPE_CHECKING:
    from nono_py import ProxyHandle

logger = logging.getLogger(__name__)

_MAVEN_REPO_SUBDIR = "m2"
# Maven's resolver lock for a local repo shared by concurrent turns.
_MAVEN_FILE_LOCK = "-Daether.syncContext.named.factory=file-lock"
_MAVEN_SETTINGS_NAME = "settings.xml"
_MAVEN_HOST_SETTINGS: tuple[str, ...] = (".m2/settings.xml",)


def _namespace(tag: str) -> str:
    return tag[1:].split("}", 1)[0] if tag.startswith("{") else ""


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


# Host settings.xml sections carried into the scratch copy, in Maven's canonical order (proxies sit
# between mirrors and profiles). Dropped: <proxies> (nono's replace them), <localRepository>
# (replaced by -Dmaven.repo.local) and <offline>. Plaintext server credentials are kept as written.
_MAVEN_REUSED_SECTIONS: tuple[str, ...] = (
    "pluginGroups",
    "servers",
    "mirrors",
    "profiles",
    "activeProfiles",
)
_MAVEN_SETTINGS_NS = "http://maven.apache.org/SETTINGS/1.0.0"
# <server> children that carry a credential; stripped wholesale when a server's password is not
# plaintext (encrypted {...} or ${...} interpolation), fail-closed.
_MAVEN_CREDENTIAL_TAGS: frozenset[str] = frozenset(
    {"username", "password", "privateKey", "passphrase"}
)
# A Maven-encrypted value is wrapped in unescaped curly braces, e.g. ``{COQLCE6DU6GtcS5P=}``.
_ENCRYPTED = re.compile(r"(?<!\\)\{.*?[^\\]\}", re.DOTALL)
# Any ``${...}`` interpolation expression (``${env.X}``, ``${user.home}``, etc.).
_INTERPOLATION = re.compile(r"\$\{[^}]*\}")


def _is_plaintext(value: str | None) -> bool:
    """True when ``value`` is a usable plaintext credential (no ``{...}`` cipher, no ``${...}``)."""
    if not value:
        return False
    return not _ENCRYPTED.search(value) and not _INTERPOLATION.search(value)


def _nono_proxy_fields(proxy: ProxyHandle) -> tuple[str, str, str] | None:
    """``(host, port, token)`` of the nono proxy from its env, or ``None`` if unparseable."""
    try:
        parsed = urlparse(proxy.env_vars().get("HTTPS_PROXY", ""))
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return None
    if not host or port is None:
        return None
    return host, str(port), _proxy_token(proxy)


def _proxy_token(proxy: ProxyHandle) -> str:
    return dict(proxy.sandbox_env()).get("NONO_PROXY_TOKEN", "")


def _strip_non_plaintext_credentials(servers: ET.Element) -> None:
    """Strip credential tags from every ``<server>`` whose password is not plaintext (in place).

    Plaintext passwords pass through untouched. An encrypted (``{...}``) or interpolated
    (``${...}``) password cannot be used in the sandbox (no master key is staged; the child has no
    dev env), so ALL of that server's ``_MAVEN_CREDENTIAL_TAGS`` are removed (fail-closed: never
    leave a half or literal secret) and a value-free warning is logged. The server keeps its id +
    non-secret config.
    """
    for server in list(servers):
        if not isinstance(server.tag, str):
            continue
        sid = ""
        password: str | None = None
        for sub in server:
            if not isinstance(sub.tag, str):
                continue
            name = _local_name(sub.tag)
            if name == "id":
                sid = (sub.text or "").strip()
            elif name == "password":
                password = sub.text
        # A server with no <password> (anonymous, or privateKey-only) is left as is.
        if password is None:
            continue
        if _is_plaintext(password):
            continue
        for sub in list(server):
            if isinstance(sub.tag, str) and _local_name(sub.tag) in _MAVEN_CREDENTIAL_TAGS:
                server.remove(sub)
        logger.warning(
            "withholding Maven credential for server %r: only plaintext passwords are supported "
            "(encrypted {...} / ${...} interpolation is not), so its credentials are stripped and "
            "auth for that repository will fail in the sandbox",
            sid,
        )


def _stage_maven_settings(
    scratch: Path,
    proxy: ProxyHandle,
    *,
    host_settings: Path | None,
) -> Path:
    """Stage ``<scratch>/settings.xml`` (0600) and return its path.

    Runner-generated because only the runner holds the proxy (and its token). The host file's
    ``_MAVEN_REUSED_SECTIONS`` (servers, mirrors, profiles, …) are copied over when it is a
    readable, parseable file; otherwise the file carries only ``<proxies>``. An unparseable proxy
    URL yields no ``<proxies>``. Best-effort throughout: none of these cases raises.

    Plaintext ``<server>`` credentials are kept exactly as written; an encrypted or interpolated
    password has its server's credentials stripped (see :func:`_strip_non_plaintext_credentials`).
    Maven reaches the repository over the normal CONNECT egress proxy (the staged ``<proxies>``
    block), like pip/uv/git; there is no reverse-proxy credential route, so a Maven repository on a
    shared host (e.g. one artifact host also serving PyPI) does not disturb other toolchains'
    access to that host.
    """
    host_root: ET.Element | None = None
    if host_settings is not None and host_settings.is_file():
        try:
            host_root = ET.parse(host_settings).getroot()
        except (OSError, ET.ParseError) as exc:
            logger.warning("ignoring unparseable host Maven settings %s: %s", host_settings, exc)
    ns = _namespace(host_root.tag) if host_root is not None else _MAVEN_SETTINGS_NS

    def q(name: str) -> str:
        return f"{{{ns}}}{name}" if ns else name

    sections: dict[str, ET.Element] = {}
    if host_root is not None:
        for section in host_root:
            if isinstance(section.tag, str) and _local_name(section.tag) in _MAVEN_REUSED_SECTIONS:
                sections.setdefault(_local_name(section.tag), section)

    if "servers" in sections:
        _strip_non_plaintext_credentials(sections["servers"])

    root = ET.Element(q("settings"))
    for name in _MAVEN_REUSED_SECTIONS:
        if name in sections:
            root.append(sections[name])
        if name == "mirrors":
            fields = _nono_proxy_fields(proxy)
            if fields is not None:
                host, port, token = fields
                proxies = ET.SubElement(root, q("proxies"))
                for protocol in ("https", "http"):
                    entry = ET.SubElement(proxies, q("proxy"))
                    for key, value in (
                        ("id", f"nono-{protocol}"),
                        ("active", "true"),
                        ("protocol", protocol),
                        ("host", host),
                        ("port", port),
                        ("username", "nono"),
                        ("password", token),
                        ("nonProxyHosts", "localhost|127.0.0.1"),
                    ):
                        ET.SubElement(entry, q(key)).text = value
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True, default_namespace=ns or None)
    path = scratch / _MAVEN_SETTINGS_NAME
    _write_private(path, data)
    return path


def _maven_args(
    deps_root: Path,
    trust: Sequence[str],
    maven_settings: Path | None,
) -> str:
    """``MAVEN_ARGS``: repo.local, file-lock, ``trust``, then ``-s``.

    Every injected path is checked space-free (Maven's launcher splits on whitespace, no quoting).
    """
    maven_args = [
        f"-Dmaven.repo.local="
        f"{_require_spacefree(deps_root / _MAVEN_REPO_SUBDIR, 'Maven local repo')}",
        _MAVEN_FILE_LOCK,
        *trust,
    ]
    if maven_settings is not None:
        maven_args += ["-s", _require_spacefree(maven_settings, "Maven settings")]
    return " ".join(maven_args)
