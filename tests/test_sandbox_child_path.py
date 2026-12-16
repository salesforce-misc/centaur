"""Unit tests for the sandbox child PATH + tool read roots (pure; no nono, not gated on support)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from centaur.sandbox import runner


def _which_map(mapping: dict[str, str | None]):
    return lambda name: mapping.get(name)


def test_child_path_prepends_real_git_and_uv_dirs_before_system(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The sandbox child execs git (harness search) and uv (implement bootstrap). Both must resolve
    # to a REAL binary before the Apple stub in /usr/bin, so their dirs are prepended (after venv
    # bin, before system). git in homebrew, uv in ~/.local/bin is the common layout.
    gitd = tmp_path / "brew" / "bin"
    uvd = tmp_path / "local" / "bin"
    gitd.mkdir(parents=True)
    uvd.mkdir(parents=True)
    monkeypatch.setattr(
        runner.shutil,
        "which",
        _which_map({"git": str(gitd / "git"), "uv": str(uvd / "uv")}),
    )
    entries = runner._child_path().split(":")

    assert entries[0] == str(Path(sys.prefix) / "bin")
    assert str(gitd) in entries and str(uvd) in entries
    # Both tool dirs precede the Apple stub dir, so neither resolves to /usr/bin.
    assert entries.index(str(gitd)) < entries.index("/usr/bin")
    assert entries.index(str(uvd)) < entries.index("/usr/bin")
    assert entries[-2:] == ["/usr/bin", "/bin"]


def test_child_path_falls_back_to_system_when_tools_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No git/uv on PATH and no developer dir: the child PATH is just venv bin + system.
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    monkeypatch.setattr(runner, "_developer_dir", lambda: None)
    entries = runner._child_path().split(":")
    assert entries == [str(Path(sys.prefix) / "bin"), "/usr/bin", "/bin"]


def _dev_dir(tmp_path: Path, *, with_usr_bin: bool = True) -> Path:
    dev = tmp_path / "Developer"
    (dev / "usr" / "bin" if with_usr_bin else dev).mkdir(parents=True)
    return dev


def test_child_path_puts_developer_dir_after_tool_dirs_and_before_system(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The /usr/bin shims (make, clang, python3) swap TMPDIR for an ungranted /var/folders dir, so
    # the real developer tools must win over them; git/uv tool dirs still come first.
    gitd = tmp_path / "brew" / "bin"
    uvd = tmp_path / "local" / "bin"
    gitd.mkdir(parents=True)
    uvd.mkdir(parents=True)
    dev = _dev_dir(tmp_path)
    monkeypatch.setattr(
        runner.shutil,
        "which",
        _which_map({"git": str(gitd / "git"), "uv": str(uvd / "uv")}),
    )
    monkeypatch.setattr(runner, "_developer_dir", lambda: dev)
    entries = runner._child_path().split(":")
    assert entries == [
        str(Path(sys.prefix) / "bin"),
        str(gitd),
        str(uvd),
        str(dev / "usr" / "bin"),
        "/usr/bin",
        "/bin",
    ]


def test_child_path_git_tool_dir_wins_over_developer_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The developer-tools git reads /etc/gitconfig, which the sandbox denies: homebrew git and the
    # developer dir both hold a git, and the homebrew one must resolve first.
    gitd = tmp_path / "brew" / "bin"
    gitd.mkdir(parents=True)
    (gitd / "git").touch()
    dev = _dev_dir(tmp_path)
    (dev / "usr" / "bin" / "git").touch()
    monkeypatch.setattr(runner.shutil, "which", _which_map({"git": str(gitd / "git")}))
    monkeypatch.setattr(runner, "_developer_dir", lambda: dev)
    entries = runner._child_path().split(":")
    first_git = next(e for e in entries if (Path(e) / "git").exists())
    assert first_git == str(gitd)
    assert entries.index(str(gitd)) < entries.index(str(dev / "usr" / "bin"))


def test_child_path_omits_developer_dir_without_usr_bin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dev = _dev_dir(tmp_path, with_usr_bin=False)
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    monkeypatch.setattr(runner, "_developer_dir", lambda: dev)
    entries = runner._child_path().split(":")
    assert entries == [str(Path(sys.prefix) / "bin"), "/usr/bin", "/bin"]


def test_child_path_developer_dir_precedes_a_usr_bin_tool_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # git found only in /usr/bin: the developer dir goes before that FIRST /usr/bin entry.
    dev = _dev_dir(tmp_path)
    monkeypatch.setattr(runner.shutil, "which", _which_map({"git": "/usr/bin/git"}))
    monkeypatch.setattr(runner, "_developer_dir", lambda: dev)
    entries = runner._child_path().split(":")
    assert entries[0] == str(Path(sys.prefix) / "bin")
    dev_bin = str(dev / "usr" / "bin")
    assert entries.count(dev_bin) == 1
    assert entries.index(dev_bin) < entries.index("/usr/bin")
    assert entries[-1] == "/bin"


def test_tool_bin_dirs_dedupes_and_skips_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shared = tmp_path / "bin"
    shared.mkdir()
    # git and uv in the same dir -> one entry; a tool whose dir doesn't exist is skipped.
    monkeypatch.setattr(
        runner.shutil,
        "which",
        _which_map({"git": str(shared / "git"), "uv": str(tmp_path / "gone" / "uv")}),
    )
    dirs = runner._tool_bin_dirs()
    assert dirs == [shared]  # uv's nonexistent dir dropped; shared dir not duplicated


def test_zoneinfo_symlink_target_is_a_read_root() -> None:
    # /usr/share/zoneinfo is a symlink to /var/db/timezone/zoneinfo on macOS; granting /usr/share
    # alone doesn't let the child follow it, so the target base must be a read root too.
    assert "/var/db/timezone" in runner._SYSTEM_READ_ROOTS
