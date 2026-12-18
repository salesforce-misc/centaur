"""Maven: the scratch ``settings.xml`` (host sections + nono proxies) and ``MAVEN_ARGS``.

Credential posture (uniform with npm/pip): the staged ``settings.xml`` carries no host credential.
The whole ``<servers>`` section is dropped (servers can also carry secret ``httpHeaders`` and keys,
so dropping the section fails closed). Each plaintext ``<server>`` whose id matches a mirror or
repository URL becomes a nono credential route in the parent instead
(:func:`centaur.sandbox.buildenv.credentials.parse_maven_servers`); encrypted (``{...}``) and
interpolated (``${...}``) passwords stay unsupported and are dropped with a warning. The host
``settings-security.xml`` (master key) is never staged.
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
from centaur.sandbox.buildenv.credentials import _local_name, strip_userinfo
from centaur.sandbox.buildenv.hostconfig import _write_private

if TYPE_CHECKING:
    from nono_py import ProxyHandle

logger = logging.getLogger(__name__)

_MAVEN_REPO_SUBDIR = "m2"
# Maven Resolver's file locks require a filesystem-safe name mapper.
_MAVEN_FILE_LOCK = (
    "-Daether.syncContext.named.factory=file-lock",
    "-Daether.syncContext.named.nameMapper=file-gav",
)
_MAVEN_SETTINGS_NAME = "settings.xml"
_MAVEN_HOST_SETTINGS: tuple[str, ...] = (".m2/settings.xml",)


def _namespace(tag: str) -> str:
    return tag[1:].split("}", 1)[0] if tag.startswith("{") else ""


# Host settings.xml sections carried into the scratch copy, in Maven's canonical order (proxies sit
# between mirrors and profiles). Dropped: <servers> (credentials become nono routes), <proxies>
# (nono's replace them), <localRepository> (replaced by -Dmaven.repo.local) and <offline>.
_MAVEN_REUSED_SECTIONS: tuple[str, ...] = (
    "pluginGroups",
    "mirrors",
    "profiles",
    "activeProfiles",
)
_MAVEN_SETTINGS_NS = "http://maven.apache.org/SETTINGS/1.0.0"

# Copy only the structure Maven needs to select a registry and resolve artifacts. Arbitrary
# profile properties, extensions, attributes and XML tails can carry host secrets.
_REPOSITORY_FIELDS = "id url layout releases snapshots"
_POLICY_FIELDS = "enabled updatePolicy checksumPolicy"
_CHILDREN = {
    "pluginGroups": "pluginGroup",
    "mirrors": "mirror",
    "mirror": "id mirrorOf mirrorOfLayouts url layout blocked",
    "profiles": "profile",
    "profile": "id activation properties repositories pluginRepositories",
    "activation": "activeByDefault jdk os property file",
    "os": "name family arch version",
    "property": "name value",
    "file": "exists missing",
    "repositories": "repository",
    "repository": _REPOSITORY_FIELDS,
    "pluginRepositories": "pluginRepository",
    "pluginRepository": _REPOSITORY_FIELDS,
    "releases": _POLICY_FIELDS,
    "snapshots": _POLICY_FIELDS,
    "activeProfiles": "activeProfile",
}
_JAVA_LEVEL = re.compile(r"\d+(?:\.\d+)?")
_ENCODING = re.compile(r"(?:UTF-?\d+|US-ASCII|ISO-8859-\d+|windows-\d+)", re.IGNORECASE)
_PROPERTIES = {
    "java.version": _JAVA_LEVEL,
    "maven.compiler.release": _JAVA_LEVEL,
    "maven.compiler.source": _JAVA_LEVEL,
    "maven.compiler.target": _JAVA_LEVEL,
    "project.build.sourceEncoding": _ENCODING,
    "project.reporting.outputEncoding": _ENCODING,
}


def _copy_section(source: ET.Element, dest: ET.Element) -> None:
    """Rebuild a supported section with clean URLs and typed build properties."""
    parent = _local_name(source.tag)
    for child in source:
        key = _local_name(child.tag)
        value = (child.text or "").strip()
        if parent == "properties":
            pattern = _PROPERTIES.get(key)
            if not pattern or not pattern.fullmatch(value):
                logger.warning("omitting unsupported host Maven profile property")
                continue
        elif key not in _CHILDREN[parent].split():
            continue
        item = ET.SubElement(dest, child.tag)
        if key in _CHILDREN or key == "properties":
            _copy_section(child, item)
        elif key == "url":
            item.text = strip_userinfo(value)
        else:
            item.text = value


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


def _stage_maven_settings(
    scratch: Path,
    proxy: ProxyHandle,
    *,
    host_settings: Path | None,
) -> Path:
    """Stage ``<scratch>/settings.xml`` (0600) and return its path.

    Rebuild supported mirror and profile settings from readable host XML. The runner adds its
    own local proxy and session token. Unsupported registry URLs fail before staging.

    ``<servers>`` is never copied: host credentials reach nono as credential routes, never this
    file. Maven reaches the repository over the CONNECT egress proxy (the staged ``<proxies>``
    block), which TLS-intercepts a routed host and adds the credential to GET/HEAD requests on
    the repository path; there is no reverse-proxy route or URL rewriting.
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

    root = ET.Element(q("settings"))
    for name in _MAVEN_REUSED_SECTIONS:
        if name in sections:
            _copy_section(sections[name], ET.SubElement(root, q(name)))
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
        *_MAVEN_FILE_LOCK,
        *trust,
    ]
    if maven_settings is not None:
        maven_args += ["-s", _require_spacefree(maven_settings, "Maven settings")]
    return " ".join(maven_args)
