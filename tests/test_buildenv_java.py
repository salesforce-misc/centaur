"""Unit tests for ``centaur.sandbox.buildenv.java``: JDK lookup, pom release, PKCS12 truststore.

``subprocess.run``/``shutil.which`` and the system CA bundle are patched on the ``java`` module
(where they are looked up), so no real ``java_home``/``keytool`` runs.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from centaur.sandbox.buildenv import java

# ---------------------------------------------------------------------------------------
# _java_home
# ---------------------------------------------------------------------------------------


def test_java_home_returns_the_reported_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jdk = tmp_path / "jdk-17.jdk" / "Contents" / "Home"
    jdk.mkdir(parents=True)
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=f"{jdk}\n", stderr="")

    monkeypatch.setattr(java.subprocess, "run", _fake_run)
    assert java._java_home(17) == jdk
    assert calls and calls[0][0] == "/usr/libexec/java_home"
    assert calls[0][1:] == ["-v", "17"]


def test_java_home_none_for_no_release_or_failed_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    def _not_called(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise AssertionError("java_home must not run without a release")

    monkeypatch.setattr(java.subprocess, "run", _not_called)
    assert java._java_home(None) is None

    def _fail(cmd: list[str], **_k: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="no JDK")

    monkeypatch.setattr(java.subprocess, "run", _fail)
    assert java._java_home(99) is None

    def _timeout(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="java_home", timeout=5)

    monkeypatch.setattr(java.subprocess, "run", _timeout)
    assert java._java_home(17) is None

    def _oserror(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise OSError("no /usr/libexec/java_home")

    monkeypatch.setattr(java.subprocess, "run", _oserror)
    assert java._java_home(17) is None


# ---------------------------------------------------------------------------------------
# pom_java_release
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("props", "expected"),
    [
        ("<maven.compiler.release>17</maven.compiler.release>", 17),
        (
            "<maven.compiler.source>11</maven.compiler.source>"
            "<maven.compiler.target>21</maven.compiler.target>",
            21,
        ),
        ("<maven.compiler.source>11</maven.compiler.source>", 11),
        ("<maven.compiler.source>1.8</maven.compiler.source>", 8),
        (
            "<maven.compiler.release>17</maven.compiler.release>"
            "<maven.compiler.target>11</maven.compiler.target>",
            17,
        ),
        ("<maven.compiler.release>${java.version}</maven.compiler.release>", None),
        ("<other>1</other>", None),
    ],
)
def test_pom_java_release(
    tmp_path: Path,
    write_pom: Callable[[Path, str], Path],
    props: str,
    expected: int | None,
) -> None:
    assert java.pom_java_release(write_pom(tmp_path, props)) == expected


def test_pom_java_release_none_without_pom(tmp_path: Path) -> None:
    assert java.pom_java_release(tmp_path) is None


# ---------------------------------------------------------------------------------------
# _truststore_flags
# ---------------------------------------------------------------------------------------


def test_truststore_flags_only_when_p12_exists(deps_root: Path) -> None:
    assert java._truststore_flags(deps_root) == []
    p12 = deps_root / "truststore" / "centaur-cacerts.p12"
    p12.parent.mkdir(parents=True)
    p12.write_bytes(b"p12")
    assert java._truststore_flags(deps_root) == [
        f"-Djavax.net.ssl.trustStore={p12}",
        "-Djavax.net.ssl.trustStoreType=PKCS12",
        "-Djavax.net.ssl.trustStorePassword=changeit",
    ]


# ---------------------------------------------------------------------------------------
# ensure_jdk_truststore
# ---------------------------------------------------------------------------------------

_PEM = "-----BEGIN CERTIFICATE-----\nMIIB{n}AAAA\n-----END CERTIFICATE-----\n"


def _bundle(tmp_path: Path, count: int) -> Path:
    bundle = tmp_path / "bundle.pem"
    bundle.write_text("".join(_PEM.format(n=i) for i in range(count)))
    return bundle


def _fake_jdk(tmp_path: Path) -> Path:
    jdk = tmp_path / "jdk"
    (jdk / "bin").mkdir(parents=True)
    keytool = jdk / "bin" / "keytool"
    keytool.write_text("#!/bin/sh\nexit 0\n")
    keytool.chmod(0o755)
    return jdk


def _keytool_recorder(monkeypatch: pytest.MonkeyPatch, *, returncode: int = 0) -> list[list[str]]:
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_k: object) -> subprocess.CompletedProcess[str]:
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        if returncode == 0 and "-keystore" in cmd:
            store = Path(cmd[cmd.index("-keystore") + 1])
            with store.open("ab") as fh:
                fh.write(b"cert")
        return subprocess.CompletedProcess(args=cmd, returncode=returncode, stdout="", stderr="")

    monkeypatch.setattr(java.subprocess, "run", _fake_run)
    monkeypatch.setattr(java.shutil, "which", lambda _name: None)
    return calls


def test_ensure_jdk_truststore_imports_one_cert_per_pem_block(
    tmp_path: Path, deps_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(java, "_system_ca_bundle", lambda: _bundle(tmp_path, 3))
    calls = _keytool_recorder(monkeypatch)
    jdk = _fake_jdk(tmp_path)

    p12 = java.ensure_jdk_truststore(deps_root, jdk)

    assert p12 == deps_root / "truststore" / "centaur-cacerts.p12"
    assert p12.is_file()
    imports = [c for c in calls if "-importcert" in c]
    assert len(imports) == 3
    for i, cmd in enumerate(imports):
        assert cmd[0] == str(jdk / "bin" / "keytool")
        assert "-noprompt" in cmd
        assert cmd[cmd.index("-alias") + 1] == f"ca-{i}"
        assert cmd[cmd.index("-storetype") + 1] == "PKCS12"
        assert cmd[cmd.index("-storepass") + 1] == "changeit"
    # No stray temp files left beside the final store.
    assert [p.name for p in (deps_root / "truststore").iterdir()] == ["centaur-cacerts.p12"]


def test_ensure_jdk_truststore_skips_build_when_present(
    tmp_path: Path, deps_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(java, "_system_ca_bundle", lambda: _bundle(tmp_path, 2))
    calls = _keytool_recorder(monkeypatch)
    p12 = deps_root / "truststore" / "centaur-cacerts.p12"
    p12.parent.mkdir(parents=True)
    p12.write_bytes(b"existing")
    assert java.ensure_jdk_truststore(deps_root, _fake_jdk(tmp_path)) == p12
    assert calls == []
    assert p12.read_bytes() == b"existing"


def test_ensure_jdk_truststore_none_without_bundle(
    tmp_path: Path, deps_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(java, "_system_ca_bundle", lambda: None)
    calls = _keytool_recorder(monkeypatch)
    assert java.ensure_jdk_truststore(deps_root, _fake_jdk(tmp_path)) is None
    assert calls == []
    assert not (deps_root / "truststore" / "centaur-cacerts.p12").exists()


def test_ensure_jdk_truststore_none_without_keytool(
    tmp_path: Path, deps_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(java, "_system_ca_bundle", lambda: _bundle(tmp_path, 2))
    calls = _keytool_recorder(monkeypatch)  # shutil.which -> None
    assert java.ensure_jdk_truststore(deps_root, None) is None
    assert java.ensure_jdk_truststore(deps_root, tmp_path / "jdk-without-bin") is None
    assert calls == []
    assert not (deps_root / "truststore" / "centaur-cacerts.p12").exists()


def test_ensure_jdk_truststore_none_when_keytool_fails(
    tmp_path: Path, deps_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(java, "_system_ca_bundle", lambda: _bundle(tmp_path, 2))
    _keytool_recorder(monkeypatch, returncode=1)
    assert java.ensure_jdk_truststore(deps_root, _fake_jdk(tmp_path)) is None
    assert not (deps_root / "truststore" / "centaur-cacerts.p12").exists()


def test_ensure_jdk_truststore_none_when_keytool_raises(
    tmp_path: Path, deps_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(java, "_system_ca_bundle", lambda: _bundle(tmp_path, 2))
    monkeypatch.setattr(java.shutil, "which", lambda _name: None)

    def _boom(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise OSError("exec failed")

    monkeypatch.setattr(java.subprocess, "run", _boom)
    assert java.ensure_jdk_truststore(deps_root, _fake_jdk(tmp_path)) is None


def test_ensure_jdk_truststore_refuses_symlinked_truststore_dir(
    tmp_path: Path, deps_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = (tmp_path / "outside").resolve()
    outside.mkdir()
    # A sandbox turn plants a symlink: __deps__/truststore -> outside.
    (deps_root / "truststore").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(java, "_system_ca_bundle", lambda: _bundle(tmp_path, 1))

    def _boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("keytool must not run when the truststore dir is a symlink")

    monkeypatch.setattr(java.subprocess, "run", _boom)
    assert java.ensure_jdk_truststore(deps_root, None) is None
    # Nothing was written through the symlink into the outside dir.
    assert list(outside.iterdir()) == []
