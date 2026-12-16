"""Unit tests for ``centaur.sandbox._host``: the CA bundle + DEVELOPER_DIR host facts shared by the
runner and the build env (pure; no nono)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from centaur.sandbox import _host


def test_system_ca_bundle_resolves_the_etc_ssl_symlink() -> None:
    # /etc/ssl/cert.pem is often a symlink, e.g. to a corporate CA bundle. The resolved path must
    # be the REAL file — its parent dir is what _build_capabilities grants so a subprocess
    # (uv/curl/pip) can follow /etc/ssl/cert.pem into it. Skip if there's no bundle here.
    ca = _host._system_ca_bundle()
    if ca is None:
        pytest.skip("no /etc/ssl/cert.pem on this host")
    assert ca.is_file()
    assert ca == ca.resolve()  # fully resolved (no remaining symlink), so its dir is grantable
    assert ca.parent.is_dir()


def test_ca_bundle_env_points_at_the_resolved_bundle() -> None:
    # The child's TLS clients (and its shell subprocesses) must verify against the system roots the
    # proxy tunnels to. _ca_bundle_env exports SSL_CERT_FILE/REQUESTS_CA_BUNDLE at the RESOLVED
    # bundle (not the /etc/ssl/cert.pem symlink, whose path is not a granted root).
    ca = _host._system_ca_bundle()
    env = _host._ca_bundle_env()
    if ca is None:
        assert env == {}
        pytest.skip("no /etc/ssl/cert.pem on this host")
    assert env == {"SSL_CERT_FILE": str(ca), "REQUESTS_CA_BUNDLE": str(ca)}
    assert env["SSL_CERT_FILE"] == str(ca.resolve())  # the real file, not the symlink path


def test_ca_bundle_env_empty_without_a_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_host, "_system_ca_bundle", lambda: None)
    assert _host._ca_bundle_env() == {}


def test_developer_dir_prefers_env_then_xcode_select(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # DEVELOPER_DIR short-circuits the /usr/bin libxcselect shims (make/otool/clang) so they don't
    # pop the CLT dialog in the sandbox. An explicit, existing $DEVELOPER_DIR beats xcode-select.
    dev = tmp_path / "Xcode.app" / "Contents" / "Developer"
    dev.mkdir(parents=True)
    monkeypatch.setenv("DEVELOPER_DIR", str(dev))
    assert _host._developer_dir() == dev.resolve()
    assert _host._developer_dir_env() == {"DEVELOPER_DIR": str(dev.resolve())}


def test_developer_dir_falls_back_to_xcode_select(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # No env override: use `xcode-select -p`'s answer when it points at a real dir.
    clt = tmp_path / "CommandLineTools"
    clt.mkdir()
    monkeypatch.delenv("DEVELOPER_DIR", raising=False)

    def _fake_run(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"{clt}\n", stderr="")

    monkeypatch.setattr(_host.subprocess, "run", _fake_run)
    assert _host._developer_dir() == clt.resolve()


def test_developer_dir_env_empty_when_nothing_resolves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Nothing exists: no env override, xcode-select fails, and the default path is absent -> {} so
    # the child env never gets an empty/invalid DEVELOPER_DIR.
    monkeypatch.delenv("DEVELOPER_DIR", raising=False)

    def _boom(*_a: object, **_k: object) -> subprocess.CompletedProcess[str]:
        raise OSError("no xcode-select")

    monkeypatch.setattr(_host.subprocess, "run", _boom)
    monkeypatch.setattr(_host, "_DEFAULT_DEVELOPER_DIR", str(tmp_path / "gone"))
    assert _host._developer_dir() is None
    assert _host._developer_dir_env() == {}
