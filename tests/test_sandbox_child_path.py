"""Unit tests for the sandbox child PATH + tool read roots (pure; no nono, not gated on support).

The PATH is laid out from a :class:`~centaur.sandbox.host.HostProfile`, passed in explicitly, plus
the dirs of the real ``git``/``uv`` found on the parent's PATH.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from centaur.sandbox import runner
from centaur.sandbox.host import HostProfile


def _which_map(mapping: dict[str, str | None]):  # type: ignore[no-untyped-def]
    return lambda name: mapping.get(name)


def _venv_bin() -> str:
    return str(Path(sys.prefix) / "bin")


def _profile(
    *,
    tools: tuple[Path, ...] = (),
    before: tuple[Path, ...] = (),
    after: tuple[Path, ...] = (),
) -> HostProfile:
    return HostProfile(
        os_name="test", path_tools=tools, path_before_system=before, path_after_system=after
    )


def test_child_path_prepends_real_git_and_uv_dirs_before_system(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The sandbox child execs git (harness search) and uv (implement bootstrap). Both must resolve
    # to a REAL binary before the system dirs, so their dirs come after the venv bin.
    gitd = tmp_path / "brew" / "bin"
    uvd = tmp_path / "local" / "bin"
    gitd.mkdir(parents=True)
    uvd.mkdir(parents=True)
    monkeypatch.setattr(
        runner.shutil, "which", _which_map({"git": str(gitd / "git"), "uv": str(uvd / "uv")})
    )
    entries = runner._child_path(_profile()).split(":")
    assert entries == [_venv_bin(), str(gitd), str(uvd), "/usr/bin", "/bin"]


def test_child_path_falls_back_to_system_when_tools_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    assert runner._child_path(_profile()).split(":") == [_venv_bin(), "/usr/bin", "/bin"]


def test_child_path_orders_toolchains_tools_developer_dir_system_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # macOS: the /usr/bin shims (make, clang, python3) swap TMPDIR for an ungranted /var/folders
    # dir, so the developer dir's real tools go before /usr/bin; Homebrew's git still beats the
    # developer-tools git, which reads /etc/gitconfig (denied in the sandbox).
    brew = tmp_path / "brew" / "bin"
    uvd = tmp_path / "local" / "bin"
    dev = tmp_path / "Developer" / "usr" / "bin"
    fallback = tmp_path / "uv-python" / "bin"
    for d in (brew, uvd, dev, fallback):
        d.mkdir(parents=True)
    monkeypatch.setattr(
        runner.shutil, "which", _which_map({"git": str(brew / "git"), "uv": str(uvd / "uv")})
    )
    profile = _profile(tools=(brew,), before=(dev,), after=(fallback,))
    assert runner._child_path(profile).split(":") == [
        _venv_bin(),
        str(brew),
        str(uvd),
        str(dev),
        "/usr/bin",
        "/bin",
        str(fallback),
    ]


def test_child_path_lists_each_dir_once_at_its_earliest_place(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # git found only in /usr/bin, and a toolchain dir that is also a tool dir: no duplicates.
    brew = tmp_path / "brew" / "bin"
    brew.mkdir(parents=True)
    monkeypatch.setattr(
        runner.shutil, "which", _which_map({"git": "/usr/bin/git", "uv": str(brew / "uv")})
    )
    entries = runner._child_path(_profile(tools=(brew,))).split(":")
    assert entries == [_venv_bin(), str(brew), "/usr/bin", "/bin"]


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
    assert runner._tool_bin_dirs() == [shared]
