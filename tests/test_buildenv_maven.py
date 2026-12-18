"""Unit tests for ``centaur.sandbox.buildenv.maven``: ``settings.xml`` staging + ``MAVEN_ARGS``.

Staging posture: the host ``settings.xml`` is staged without its ``<servers>`` section (plaintext
credentials become nono routes in the parent); mirrors, profiles and the nono proxies are kept. The
host ``settings-security.xml`` (master key) is never staged.
"""

from __future__ import annotations

import base64
import os
import stat
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from centaur.sandbox.buildenv import BuildEnvError, credentials, maven

FILE_LOCK = "-Daether.syncContext.named.factory=file-lock"
FILE_GAV = "-Daether.syncContext.named.nameMapper=file-gav"


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _elements(root: ET.Element, name: str) -> list[ET.Element]:
    return [el for el in root.iter() if _local(el.tag) == name]


def _child_text(el: ET.Element, name: str) -> str | None:
    for child in el:
        if _local(child.tag) == name:
            return (child.text or "").strip()
    return None


def _write(tmp_path: Path, xml: str) -> Path:
    home = tmp_path / "home" / ".m2"
    home.mkdir(parents=True, exist_ok=True)
    path = home / "settings.xml"
    path.write_text(xml)
    return path


# ---------------------------------------------------------------------------------------
# _stage_maven_settings: structure, proxy block, plaintext credentials
# ---------------------------------------------------------------------------------------


def test_stage_maven_settings_merges_host_sections_in_canonical_order(
    tmp_path: Path, scratch: Path, fake_proxy: Any, host_settings: Any
) -> None:
    host = host_settings.write(tmp_path / "home")
    path = maven._stage_maven_settings(scratch, fake_proxy(token="tok"), host_settings=host)
    assert path == scratch / "settings.xml"
    assert _mode(path) == 0o600
    root = ET.fromstring(path.read_text())
    assert [_local(c.tag) for c in root] == [
        "mirrors",
        "proxies",
        "profiles",
        "activeProfiles",
    ]
    # Host <localRepository>/<offline>/<proxies> are dropped; nono proxies replace them.
    assert not _elements(root, "localRepository")
    assert not _elements(root, "offline")
    assert "corp-proxy.example" not in path.read_text()
    proxies = _elements(root, "proxy")
    assert [_child_text(p, "protocol") for p in proxies] == ["https", "http"]
    for proxy in proxies:
        assert _child_text(proxy, "password") == "tok"


def test_stage_maven_settings_drops_servers_and_keeps_mirrors_profiles_and_proxies(
    tmp_path: Path, scratch: Path, fake_proxy: Any, host_settings: Any
) -> None:
    # Host credentials become nono routes in the parent; the staged file carries none of them.
    host = host_settings.write(tmp_path / "home")
    path = maven._stage_maven_settings(scratch, fake_proxy(token="tok"), host_settings=host)
    body = path.read_text()
    root = ET.fromstring(body)
    assert host_settings.password not in body
    assert not _elements(root, "servers")
    assert not _elements(root, "server")
    assert [_child_text(m, "url") for m in _elements(root, "mirror")] == [
        "https://repo.example.com/repository/public"
    ]
    assert [_child_text(p, "id") for p in _elements(root, "profile")] == ["corp"]
    assert [(a.text or "").strip() for a in _elements(root, "activeProfile")] == ["corp"]
    assert len(_elements(root, "proxy")) == 2


def test_stage_maven_settings_drops_every_server_credential_form(
    tmp_path: Path, scratch: Path, fake_proxy: Any
) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<settings xmlns="http://maven.apache.org/SETTINGS/1.0.0">
  <servers>
    <server><id>enc</id><username>u</username><password>{COQLCE6DU6GtcS5P=}</password>
      <configuration><timeout>120</timeout></configuration></server>
    <server><id>env</id><username>${env.MVN_USER}</username>
      <password>${env.MVN_PASS}</password></server>
    <server><id>plain</id><username>u</username><password>plain-pw</password></server>
    <server><id>hdr</id><configuration><httpHeaders><property><name>X-Token</name>
      <value>hdr-SECRET</value></property></httpHeaders></configuration></server>
  </servers>
</settings>
"""
    host = _write(tmp_path, xml)
    body = maven._stage_maven_settings(scratch, fake_proxy(), host_settings=host).read_text()
    for secret in ("{COQLCE6DU6GtcS5P=}", "${env.MVN_PASS}", "plain-pw", "hdr-SECRET"):
        assert secret not in body
    assert not _elements(ET.fromstring(body), "server")


def test_stage_maven_profiles_and_mirrors_keep_only_resolution_settings(
    tmp_path: Path, scratch: Path, fake_proxy: Any
) -> None:
    host = _write(
        tmp_path,
        """<settings>
      <servers><server><id>mirror</id><username>u</username><password>SERVER</password>
      </server></servers>
      <mirrors><mirror><id>mirror</id><mirrorOf>*</mirrorOf>
        <url>https://x:INLINE@repo.example/m2/</url></mirror></mirrors>
      <profiles><profile secret="SECRET"><id>corp</id>
        <activation><activeByDefault>true</activeByDefault></activation>
        <properties><arbitrary>SECRET</arbitrary><maven.compiler.release>17</maven.compiler.release>
        </properties>
        <pluginRepositories><pluginRepository><id>plugins</id>
          <url>https://u:PLUGIN@plugins.example/group</url>
          <snapshots><enabled>false</enabled></snapshots>
        </pluginRepository></pluginRepositories>
      </profile><profile><id>inactive</id><properties><password>SECRET</password></properties>
      </profile></profiles>
    </settings>""",
    )
    routes = credentials.parse_maven_servers(ET.parse(host).getroot())
    assert [(r.host, r.path_prefix, base64.b64decode(r.value)) for r in routes] == [
        ("repo.example", "/m2", b"u:SERVER"),
        ("plugins.example", "/group", b"u:PLUGIN"),
    ]
    path = maven._stage_maven_settings(scratch, fake_proxy(token="SESSION"), host_settings=host)
    body = path.read_text()
    assert all(marker not in body for marker in ("SECRET", "SERVER", "INLINE", "PLUGIN"))
    root = ET.fromstring(body)
    assert root.findtext("mirrors/mirror/url") == "https://repo.example/m2/"
    assert root.findtext("proxies/proxy/password") == "SESSION"
    profile = root.find("profiles/profile")
    assert profile is not None
    assert profile.findtext("activation/activeByDefault") == "true"
    assert profile.findtext("properties/maven.compiler.release") == "17"
    assert profile.findtext("pluginRepositories/pluginRepository/snapshots/enabled") == "false"
    assert profile.findtext("pluginRepositories/pluginRepository/url") == (
        "https://plugins.example/group"
    )


def test_stage_maven_settings_without_host_file_writes_only_proxies(
    scratch: Path, fake_proxy: Any
) -> None:
    path = maven._stage_maven_settings(scratch, fake_proxy(token="tok"), host_settings=None)
    assert _mode(path) == 0o600
    root = ET.fromstring(path.read_text())
    assert len(_elements(root, "proxy")) == 2
    assert not _elements(root, "server")
    assert not _elements(root, "mirror")


def test_stage_maven_settings_with_missing_host_path_writes_only_proxies(
    tmp_path: Path, scratch: Path, fake_proxy: Any
) -> None:
    path = maven._stage_maven_settings(
        scratch, fake_proxy(), host_settings=tmp_path / "nope" / "settings.xml"
    )
    root = ET.fromstring(path.read_text())
    assert len(_elements(root, "proxy")) == 2
    assert not _elements(root, "server")


def test_stage_maven_settings_with_malformed_host_file_writes_only_proxies(
    tmp_path: Path, scratch: Path, fake_proxy: Any
) -> None:
    host = tmp_path / "settings.xml"
    host.write_text("<settings><servers><server><id>x</id></servers>")  # unbalanced
    path = maven._stage_maven_settings(scratch, fake_proxy(), host_settings=host)
    assert _mode(path) == 0o600
    root = ET.fromstring(path.read_text())
    assert len(_elements(root, "proxy")) == 2
    assert not _elements(root, "server")


def test_stage_maven_settings_with_unparseable_proxy_url_still_writes_a_file(
    tmp_path: Path, scratch: Path, fake_proxy: Any, host_settings: Any
) -> None:
    host = host_settings.write(tmp_path / "home")
    path = maven._stage_maven_settings(scratch, fake_proxy(url="garbage"), host_settings=host)
    assert path.is_file()
    root = ET.fromstring(path.read_text())
    assert not _elements(root, "proxy")
    assert [_child_text(m, "id") for m in _elements(root, "mirror")] == ["artifacts-mirror"]


def test_stage_maven_settings_never_stages_settings_security(
    tmp_path: Path, scratch: Path, fake_proxy: Any, host_settings: Any
) -> None:
    # The master key file is never staged (plaintext-only posture).
    host = host_settings.write(tmp_path / "home")
    (host.parent / "settings-security.xml").write_text(
        "<settingsSecurity><master>SECRET-master</master></settingsSecurity>"
    )
    maven._stage_maven_settings(scratch, fake_proxy(), host_settings=host)
    assert not (scratch / "settings-security.xml").exists()
    for staged in scratch.rglob("*"):
        if staged.is_file():
            assert "SECRET-master" not in staged.read_text(errors="ignore")


# ---------------------------------------------------------------------------------------
# _maven_args
# ---------------------------------------------------------------------------------------

TRUST = ["-Dtrust=a", "-Dtrust=b"]


def test_maven_args_order_repo_lock_trust_settings(deps_root: Path, scratch: Path) -> None:
    settings_xml = scratch / "settings.xml"
    args = maven._maven_args(deps_root, TRUST, settings_xml)
    assert args == " ".join(
        [
            f"-Dmaven.repo.local={deps_root / 'm2'}",
            FILE_LOCK,
            FILE_GAV,
            *TRUST,
            "-s",
            str(settings_xml),
        ]
    )
    assert "-Dsettings.security" not in args


def test_maven_args_minimal(deps_root: Path) -> None:
    assert maven._maven_args(deps_root, [], None) == (
        f"-Dmaven.repo.local={deps_root / 'm2'} {FILE_LOCK} {FILE_GAV}"
    )


def test_maven_args_checks_paths_space_free(tmp_path: Path) -> None:
    spaced = (tmp_path / "has space").resolve()
    clean = (tmp_path / "clean").resolve()
    with pytest.raises(BuildEnvError, match="Maven local repo"):
        maven._maven_args(spaced, [], spaced / "settings.xml")
    with pytest.raises(BuildEnvError, match="Maven settings"):
        maven._maven_args(clean, [], spaced / "settings.xml")
