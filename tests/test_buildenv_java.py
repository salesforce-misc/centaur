"""Unit tests for ``centaur.sandbox.buildenv.java``: pom release and the PKCS12 truststore.

``subprocess.run``/``shutil.which`` are patched on the ``java`` module (where they are looked up),
so no real ``keytool`` runs. Locating a JDK is a host-profile concern, tested with the host
providers (``test_sandbox_host.py``).
"""

from __future__ import annotations

import os
import stat
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from centaur.sandbox.buildenv import java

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


def test_truststore_flags_name_the_given_p12_or_nothing(tmp_path: Path) -> None:
    assert java._truststore_flags(None) == []
    p12 = tmp_path / "trust" / "centaur-cacerts.p12"
    p12.parent.mkdir(parents=True)
    p12.write_bytes(b"p12")
    assert java._truststore_flags(p12) == [
        f"-Djavax.net.ssl.trustStore={p12}",
        "-Djavax.net.ssl.trustStoreType=PKCS12",
        "-Djavax.net.ssl.trustStorePassword=changeit",
    ]


# ---------------------------------------------------------------------------------------
# ensure_jdk_truststore: built from the copied CA bundle (system roots + intercept CA) in a
# parent-owned trust dir
# ---------------------------------------------------------------------------------------

_PEM = "-----BEGIN CERTIFICATE-----\nMIIB{n}AAAA\n-----END CERTIFICATE-----\n"


def _bundle(tmp_path: Path, count: int, *, name: str = "bundle.pem") -> Path:
    """A CA bundle: ``count - 1`` system roots followed by one intercept CA block."""
    bundle = tmp_path / name
    bundle.write_text("".join(_PEM.format(n=i) for i in range(count)))
    return bundle


def _trust_dir(tmp_path: Path) -> Path:
    trust = (tmp_path / "state" / "trust" / "0123456789abcdef").resolve()
    trust.mkdir(parents=True)
    return trust


def _fake_jdk(tmp_path: Path) -> Path:
    jdk = tmp_path / "jdk"
    (jdk / "bin").mkdir(parents=True)
    keytool = jdk / "bin" / "keytool"
    keytool.write_text("#!/bin/sh\nexit 0\n")
    keytool.chmod(0o755)
    return jdk


def _keytool_recorder(
    monkeypatch: pytest.MonkeyPatch, *, returncode: int = 0
) -> list[tuple[list[str], str]]:
    calls: list[tuple[list[str], str]] = []

    def _fake_run(cmd: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        cmd = [str(c) for c in cmd]
        calls.append((cmd, str(k.get("input", ""))))
        if returncode == 0 and "-keystore" in cmd:
            store = Path(cmd[cmd.index("-keystore") + 1])
            with store.open("ab") as fh:
                fh.write(b"cert")
        return subprocess.CompletedProcess(args=cmd, returncode=returncode, stdout="", stderr="")

    monkeypatch.setattr(java.subprocess, "run", _fake_run)
    monkeypatch.setattr(java.shutil, "which", lambda _name: None)
    return calls


def test_ensure_jdk_truststore_imports_every_root_and_the_intercept_ca(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _keytool_recorder(monkeypatch)
    jdk = _fake_jdk(tmp_path)
    trust = _trust_dir(tmp_path)
    bundle = _bundle(tmp_path, 3)

    p12 = java.ensure_jdk_truststore(trust, jdk, bundle)

    assert p12 == trust / "centaur-cacerts.p12"
    assert p12.is_file()
    imports = [(c, stdin) for c, stdin in calls if "-importcert" in c]
    assert len(imports) == 3
    # The last block of the bundle is the intercept CA: it is imported like every system root.
    assert "MIIB2AAAA" in imports[-1][1]
    for i, (cmd, _stdin) in enumerate(imports):
        assert cmd[0] == str(jdk / "bin" / "keytool")
        assert "-noprompt" in cmd
        assert cmd[cmd.index("-alias") + 1] == f"ca-{i}"
        assert cmd[cmd.index("-storetype") + 1] == "PKCS12"
        assert cmd[cmd.index("-storepass") + 1] == "changeit"
    # No stray temp files left beside the final store.
    assert [p.name for p in trust.iterdir()] == ["centaur-cacerts.p12"]


def test_ensure_jdk_truststore_reuses_a_regular_file_owned_by_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _keytool_recorder(monkeypatch)
    trust = _trust_dir(tmp_path)
    p12 = trust / "centaur-cacerts.p12"
    p12.write_bytes(b"existing")
    assert java.ensure_jdk_truststore(trust, _fake_jdk(tmp_path), _bundle(tmp_path, 2)) == p12
    assert calls == []
    assert p12.read_bytes() == b"existing"


def test_ensure_jdk_truststore_rebuilds_a_symlinked_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _keytool_recorder(monkeypatch)
    trust = _trust_dir(tmp_path)
    planted = tmp_path / "planted.p12"
    planted.write_bytes(b"attacker")
    p12 = trust / "centaur-cacerts.p12"
    p12.symlink_to(planted)

    assert java.ensure_jdk_truststore(trust, _fake_jdk(tmp_path), _bundle(tmp_path, 2)) == p12

    assert not p12.is_symlink()
    assert p12.is_file()
    assert len([c for c, _ in calls if "-importcert" in c]) == 2
    assert planted.read_bytes() == b"attacker"  # never written through


def test_ensure_jdk_truststore_rebuilds_a_non_regular_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _keytool_recorder(monkeypatch)
    trust = _trust_dir(tmp_path)
    p12 = trust / "centaur-cacerts.p12"
    os.mkfifo(p12)

    assert java.ensure_jdk_truststore(trust, _fake_jdk(tmp_path), _bundle(tmp_path, 2)) == p12

    assert stat.S_ISREG(os.lstat(p12).st_mode)
    assert len([c for c, _ in calls if "-importcert" in c]) == 2


def test_ensure_jdk_truststore_rebuilds_a_store_owned_by_another_uid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _keytool_recorder(monkeypatch)
    trust = _trust_dir(tmp_path)
    p12 = trust / "centaur-cacerts.p12"
    p12.write_bytes(b"foreign")
    real_uid = os.getuid()
    monkeypatch.setattr(java.os, "getuid", lambda: real_uid + 1)

    assert java.ensure_jdk_truststore(trust, _fake_jdk(tmp_path), _bundle(tmp_path, 2)) == p12

    assert p12.read_bytes() != b"foreign"
    assert len([c for c, _ in calls if "-importcert" in c]) == 2


def test_ensure_jdk_truststore_none_without_keytool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _keytool_recorder(monkeypatch)  # shutil.which -> None
    trust = _trust_dir(tmp_path)
    bundle = _bundle(tmp_path, 2)
    assert java.ensure_jdk_truststore(trust, None, bundle) is None
    assert java.ensure_jdk_truststore(trust, tmp_path / "jdk-without-bin", bundle) is None
    assert calls == []
    assert not (trust / "centaur-cacerts.p12").exists()


def test_ensure_jdk_truststore_none_when_keytool_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _keytool_recorder(monkeypatch, returncode=1)
    trust = _trust_dir(tmp_path)
    assert java.ensure_jdk_truststore(trust, _fake_jdk(tmp_path), _bundle(tmp_path, 2)) is None
    assert not (trust / "centaur-cacerts.p12").exists()


def test_ensure_jdk_truststore_none_when_keytool_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(java.shutil, "which", lambda _name: None)

    def _boom(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise OSError("exec failed")

    monkeypatch.setattr(java.subprocess, "run", _boom)
    trust = _trust_dir(tmp_path)
    assert java.ensure_jdk_truststore(trust, _fake_jdk(tmp_path), _bundle(tmp_path, 2)) is None


def test_ensure_jdk_truststore_none_for_a_bundle_without_certificates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _keytool_recorder(monkeypatch)
    trust = _trust_dir(tmp_path)
    empty = tmp_path / "empty.pem"
    empty.write_text("")
    assert java.ensure_jdk_truststore(trust, _fake_jdk(tmp_path), empty) is None
    assert calls == []
