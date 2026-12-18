"""Unit tests for ``centaur.sandbox.buildenv.hostconfig``: locating + staging host config."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from centaur.sandbox.buildenv import hostconfig


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


# ---------------------------------------------------------------------------------------
# locate_host_config
# ---------------------------------------------------------------------------------------


def test_locate_host_config_prefers_existing_override_var(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / ".npmrc").write_text("x")
    override = tmp_path / "elsewhere.npmrc"
    override.write_text("y")
    env = {"HOME": str(home), "NPM_CONFIG_USERCONFIG": str(override)}
    assert hostconfig.locate_host_config("NPM_CONFIG_USERCONFIG", (".npmrc",), env=env) == override


def test_locate_host_config_ignores_missing_override_and_uses_first_default(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    (home / ".pip").mkdir(parents=True)
    (home / ".pip" / "pip.conf").write_text("[global]\n")
    (home / ".config" / "pip").mkdir(parents=True)
    (home / ".config" / "pip" / "pip.conf").write_text("[global]\n")
    env = {"HOME": str(home), "PIP_CONFIG_FILE": str(tmp_path / "gone.conf")}
    found = hostconfig.locate_host_config(
        "PIP_CONFIG_FILE",
        (
            ".config/pip/pip.conf",
            "Library/Application Support/pip/pip.conf",
            ".pip/pip.conf",
        ),
        env=env,
    )
    assert found == home / ".config" / "pip" / "pip.conf"
    # The first default missing -> falls through to a later one.
    (home / ".config" / "pip" / "pip.conf").unlink()
    found2 = hostconfig.locate_host_config(
        "PIP_CONFIG_FILE",
        (".config/pip/pip.conf", ".pip/pip.conf"),
        env=env,
    )
    assert found2 == home / ".pip" / "pip.conf"


def test_locate_host_config_returns_none_when_nothing_exists(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    assert (
        hostconfig.locate_host_config(None, (".m2/settings.xml",), env={"HOME": str(home)}) is None
    )
    assert hostconfig.locate_host_config("NPM_CONFIG_USERCONFIG", (".npmrc",), env={}) is None


def test_locate_host_config_defaults_to_the_parent_process_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".m2").mkdir(parents=True)
    (home / ".m2" / "settings.xml").write_text("<settings/>")
    monkeypatch.setenv("HOME", str(home))
    found = hostconfig.locate_host_config(None, (".m2/settings.xml",))
    assert found == home / ".m2" / "settings.xml"


def test_pip_config_opt_out_does_not_fall_back_to_home(tmp_path: Path) -> None:
    (tmp_path / "pip.conf").write_text("[global]\n")
    env = {"HOME": str(tmp_path), "PIP_CONFIG_FILE": os.devnull}
    assert hostconfig.locate_host_config("PIP_CONFIG_FILE", ("pip.conf",), env=env) is None


# ---------------------------------------------------------------------------------------
# _stage_host_configs
# ---------------------------------------------------------------------------------------


def test_stage_host_configs_writes_credential_free_npm_and_pip_and_skips_unknown(
    tmp_path: Path, scratch: Path
) -> None:
    npmrc = tmp_path / "host.npmrc"
    npmrc.write_text(
        "registry=https://registry.example/npm/\n"
        "@acme:registry=https://registry.example/acme/\n"
        "//registry.example/:_authToken=npm-SECRET\n"
    )
    pipconf = tmp_path / "host-pip.conf"
    pipconf.write_text(
        "[global]\nindex-url = https://u:pip-SECRET@nx.example/repository/pypi-all/simple\n"
    )
    other = tmp_path / "cargo.toml"
    other.write_text("x")

    staged = hostconfig._stage_host_configs(
        scratch, (("npm", npmrc), ("cargo", other), ("pip", pipconf))
    )

    assert staged == (("npm", scratch / "npmrc"), ("pip", scratch / "pip.conf"))
    staged_npmrc = (scratch / "npmrc").read_text()
    assert "registry=https://registry.example/npm/" in staged_npmrc
    assert "@acme:registry=https://registry.example/acme/" in staged_npmrc
    assert "npm-SECRET" not in staged_npmrc
    assert "_authToken" not in staged_npmrc
    staged_pip = (scratch / "pip.conf").read_text()
    assert "https://nx.example/repository/pypi-all/simple" in staged_pip
    assert "pip-SECRET" not in staged_pip
    assert "u:" not in staged_pip
    assert _mode(scratch / "npmrc") == 0o600
    assert _mode(scratch / "pip.conf") == 0o600
    assert sorted(p.name for p in scratch.iterdir()) == ["npmrc", "pip.conf"]


def test_stage_host_configs_skips_an_unreadable_source(tmp_path: Path, scratch: Path) -> None:
    staged = hostconfig._stage_host_configs(scratch, (("npm", tmp_path / "missing.npmrc"),))
    assert staged == ()
    assert list(scratch.iterdir()) == []


# ---------------------------------------------------------------------------------------
# _host_config_env
# ---------------------------------------------------------------------------------------


def test_host_config_env_override_vars_in_staged_order(scratch: Path) -> None:
    pip = scratch / "pip.conf"
    npm = scratch / "npmrc"
    overrides, staged = hostconfig._host_config_env((("pip", pip), ("npm", npm)))
    assert list(overrides.items()) == [
        ("PIP_CONFIG_FILE", str(pip)),
        ("NPM_CONFIG_USERCONFIG", str(npm)),
    ]
    assert staged == {"pip", "npm"}


# ---------------------------------------------------------------------------------------
# worktree_ecosystems: the gating table
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        ("package.json", {"npm"}),
        ("pyproject.toml", {"pip"}),
        ("requirements.txt", {"pip"}),
        ("requirements-dev.txt", {"pip"}),
        ("setup.py", {"pip"}),
        ("setup.cfg", {"pip"}),
        ("uv.lock", {"pip"}),
        ("pom.xml", {"maven"}),
    ],
)
def test_worktree_ecosystems_from_root_markers(
    tmp_path: Path, marker: str, expected: set[str]
) -> None:
    (tmp_path / marker).write_text("x")
    assert hostconfig.worktree_ecosystems(tmp_path) == frozenset(expected)


def test_worktree_ecosystems_empty_without_markers_and_ignores_a_nested_pom(
    tmp_path: Path,
) -> None:
    (tmp_path / "README.md").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "pom.xml").write_text("x")
    assert hostconfig.worktree_ecosystems(tmp_path) == frozenset()


def test_worktree_ecosystems_reports_every_present_ecosystem(tmp_path: Path) -> None:
    for marker in ("package.json", "pyproject.toml", "pom.xml"):
        (tmp_path / marker).write_text("x")
    assert hostconfig.worktree_ecosystems(tmp_path) == frozenset({"npm", "pip", "maven"})


def test_host_config_env_counts_an_unknown_ecosystem_as_staged(scratch: Path) -> None:
    overrides, staged = hostconfig._host_config_env((("cargo", scratch / "x"),))
    assert overrides == {}
    assert staged == {"cargo"}
    assert hostconfig._host_config_env(()) == ({}, set())
