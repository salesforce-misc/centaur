"""Tests for ``centaur configure`` (``src/centaur/configure.py``, wired in ``src/centaur/cli.py``).

``configure(choice, *, url, api_key_command, force, env, out, err) -> int`` writes a minimal config
(schema_version, the ``[llm]`` tables, the six model slots) to the XDG path ``load_settings`` reads,
checks it through ``load_settings`` before it replaces anything, then resolves the provider key the
way the server will and only WARNS when it does not resolve. It never prints a key and makes no
network call.
"""

from __future__ import annotations

import io
import socket
import tomllib
from pathlib import Path
from typing import Any

import pytest

from centaur import cli, config
from centaur.config import ConfigError, load_settings

_KEY_ENVS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "gateway": "LLM_GATEWAY_API_KEY",
}
_NATIVE = ("anthropic", "openai", "openrouter")
_GW_URL = "https://gw.example/v1"

# (main, reviewer) per choice, as `centaur configure` writes them.
_MODELS = {
    "anthropic": ("anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5-5"),
    "openrouter": (
        "openrouter:anthropic/claude-opus-5.5",
        "openrouter:anthropic/claude-sonnet-5.5",
    ),
    "openai": ("openai:gpt-6.2-sol", "openai:gpt-6.1-terra"),
    "gateway": ("claude-opus-5-5", "claude-sonnet-5-5"),
}
_MAIN_SLOTS = (("plan", "defaults"), ("implement", "defaults"), ("verify", "defaults"))
_REVIEWER_SLOTS = (("plan", "reviewer"), ("implement", "reviewer"), ("reflect", "defaults"))
_MAIN_AGENTS = (
    "plan.planner",
    "implement.discoverer",
    "implement.test_author",
    "implement.implementer",
    "verify.verifier",
)
_REVIEWER_AGENTS = ("plan.reviewer", "implement.reviewer", "reflect.judge")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (*_KEY_ENVS.values(), "XDG_CONFIG_HOME"):
        monkeypatch.delenv(var, raising=False)


class _Run:
    def __init__(self, code: int, out: str, err: str, target: Path) -> None:
        self.code = code
        self.out = out
        self.err = err
        self.target = target


def _configure(
    tmp_path: Path,
    choice: str,
    *,
    url: str | None = None,
    api_key_command: str | None = None,
    force: bool = False,
) -> _Run:
    from centaur.configure import configure

    env = {"XDG_CONFIG_HOME": str(tmp_path / "xdg")}
    out, err = io.StringIO(), io.StringIO()
    code = configure(
        choice,  # type: ignore[arg-type]
        url=url,
        api_key_command=api_key_command,
        force=force,
        env=env,
        out=out,
        err=err,
    )
    return _Run(code, out.getvalue(), err.getvalue(), config.default_config_path(env))


def _url_for(choice: str) -> str | None:
    return _GW_URL if choice == "gateway" else None


def _parsed(target: Path) -> dict[str, Any]:
    return tomllib.loads(target.read_text())


# --- native + gateway configs with the documented ids in all six slots ----------------------------


@pytest.mark.parametrize("choice", _NATIVE)
def test_native_choice_writes_documented_models_in_all_six_slots(
    tmp_path: Path, choice: str
) -> None:
    run = _configure(tmp_path, choice)
    assert run.code == 0, run.err
    doc = _parsed(run.target)
    main, reviewer = _MODELS[choice]
    assert doc["llm"]["backend"] == "native"
    for table, sub in _MAIN_SLOTS:
        assert doc[table][sub]["model"] == main, (table, sub)
    for table, sub in _REVIEWER_SLOTS:
        assert doc[table][sub]["model"] == reviewer, (table, sub)
    settings = load_settings(run.target)
    for agent in _MAIN_AGENTS:
        assert settings.agent_model(agent) == main, agent  # type: ignore[arg-type]
    for agent in _REVIEWER_AGENTS:
        assert settings.agent_model(agent) == reviewer, agent  # type: ignore[arg-type]


def test_gateway_choice_writes_url_and_bare_ids(tmp_path: Path) -> None:
    run = _configure(tmp_path, "gateway", url=_GW_URL)
    assert run.code == 0, run.err
    doc = _parsed(run.target)
    assert doc["llm"]["backend"] == "gateway"
    assert doc["llm"]["gateway"]["base_url"] == _GW_URL
    for table, sub in _MAIN_SLOTS:
        assert doc[table][sub]["model"] == "claude-opus-5-5", (table, sub)
    for table, sub in _REVIEWER_SLOTS:
        assert doc[table][sub]["model"] == "claude-sonnet-5-5", (table, sub)
    settings = load_settings(run.target)
    assert settings.gateway_url == _GW_URL
    for agent in _MAIN_AGENTS:
        assert settings.agent_model(agent) == "claude-opus-5-5", agent  # type: ignore[arg-type]
    for agent in _REVIEWER_AGENTS:
        assert settings.agent_model(agent) == "claude-sonnet-5-5", agent  # type: ignore[arg-type]


def test_configure_models_table_matches_the_documented_models() -> None:
    from centaur.configure import CONFIGURE_MODELS

    assert {k: tuple(v) for k, v in CONFIGURE_MODELS.items()} == _MODELS


# --- --url is required for gateway and rejected for native ----------------------------------------


def _expect_failure(tmp_path: Path, choice: str, url: str | None) -> None:
    try:
        run = _configure(tmp_path, choice, url=url)
    except ConfigError:
        pass
    else:
        assert run.code != 0
    target = config.default_config_path({"XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    assert not target.exists()
    assert not target.parent.exists() or list(target.parent.iterdir()) == []


def test_gateway_without_url_fails_and_writes_nothing(tmp_path: Path) -> None:
    _expect_failure(tmp_path, "gateway", None)


@pytest.mark.parametrize("choice", _NATIVE)
def test_native_with_url_fails_and_writes_nothing(tmp_path: Path, choice: str) -> None:
    _expect_failure(tmp_path, choice, _GW_URL)


# --- --api-key-command lands in the matching provider table only ----------------------------------


@pytest.mark.parametrize("choice", [*_NATIVE, "gateway"])
def test_api_key_command_is_written_to_the_matching_table_only(tmp_path: Path, choice: str) -> None:
    # configure RUNS the command for its key check, so tests use a harmless builtin, never a real
    # secret-store CLI (op, pass, ...) that may be installed on the host.
    command = "printf centaur-test-key"
    run = _configure(tmp_path, choice, url=_url_for(choice), api_key_command=command)
    assert run.code == 0, run.err
    llm = _parsed(run.target)["llm"]
    assert llm[choice]["api_key_command"] == command
    others = {"anthropic", "openai", "openrouter", "gateway"} - {choice}
    assert not others & set(llm), llm
    assert load_settings(run.target).llm.key_command(choice) == command


@pytest.mark.parametrize("choice", _NATIVE)
def test_native_without_api_key_command_has_no_provider_table(tmp_path: Path, choice: str) -> None:
    run = _configure(tmp_path, choice)
    assert run.code == 0, run.err
    llm = _parsed(run.target)["llm"]
    assert set(llm) == {"backend"}


def test_api_key_command_never_appears_in_a_comment(tmp_path: Path) -> None:
    command = "printf centaur-comment-probe"
    run = _configure(tmp_path, "anthropic", api_key_command=command)
    assert run.code == 0, run.err
    comments = [ln for ln in run.target.read_text().splitlines() if ln.lstrip().startswith("#")]
    assert all(command not in ln for ln in comments), comments


# --- argparse: no prefix abbreviation, so --api-key can never become --api-key-command -----------


def test_cli_rejects_api_key_abbreviation_and_writes_no_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    with pytest.raises(SystemExit) as info:
        cli.main(["configure", "anthropic", "--api-key", "sk-x"])
    assert info.value.code != 0
    written = [p for p in tmp_path.rglob("*") if p.is_file() and "sk-x" in p.read_text()]
    assert written == []
    assert not (xdg / "centaur" / "config.toml").exists()
    captured = capsys.readouterr()
    assert "sk-x" not in captured.out


def test_cli_configure_writes_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-cli")
    try:
        cli.main(["configure", "anthropic"])
    except SystemExit as exc:  # a handler may exit 0 explicitly
        assert exc.code in (0, None)
    target = xdg / "centaur" / "config.toml"
    assert target.exists()
    assert str(target) in capsys.readouterr().out
    load_settings(target)


def test_cli_gateway_without_url_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    with pytest.raises(SystemExit) as info:
        cli.main(["configure", "gateway"])
    assert info.value.code not in (0, None)
    assert "--url" in capsys.readouterr().err
    assert not (tmp_path / "xdg" / "centaur" / "config.toml").exists()


def test_cli_rejects_an_unknown_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    with pytest.raises(SystemExit) as info:
        cli.main(["configure", "google"])
    assert info.value.code != 0


# --- never overwrite without --force; --force moves the old file to config.toml.bak ---------------


def test_existing_config_is_untouched_without_force(tmp_path: Path) -> None:
    target = config.default_config_path({"XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    target.parent.mkdir(parents=True)
    original = b"# operator's hand-edited config\nschema_version = 1\n"
    target.write_bytes(original)
    run = _configure(tmp_path, "openai")
    assert run.code != 0
    assert target.read_bytes() == original
    assert str(target) in run.out + run.err
    assert "--force" in run.out + run.err
    assert sorted(p.name for p in target.parent.iterdir()) == ["config.toml"]


def test_force_moves_the_old_config_to_bak(tmp_path: Path) -> None:
    target = config.default_config_path({"XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    target.parent.mkdir(parents=True)
    original = b"# old\nschema_version = 1\n"
    target.write_bytes(original)
    run = _configure(tmp_path, "openai", force=True)
    assert run.code == 0, run.err
    assert (target.parent / "config.toml.bak").read_bytes() == original
    assert _parsed(target)["plan"]["defaults"]["model"] == "openai:gpt-6.2-sol"
    # Atomic write: no temp file left behind.
    assert sorted(p.name for p in target.parent.iterdir()) == ["config.toml", "config.toml.bak"]


def _race_in_a_config(monkeypatch: pytest.MonkeyPatch, racer: bytes) -> None:
    """Make a config appear between configure's existence check and its commit.

    Wraps the validation ``load_settings`` call (which runs after the check) to write ``racer`` to
    the real target first, as a concurrent ``centaur configure`` would.
    """
    from centaur import configure as configure_mod

    real = configure_mod.load_settings

    def racing_load(path: Path) -> config.Settings:
        (path.parent / "config.toml").write_bytes(racer)
        return real(path)

    monkeypatch.setattr(configure_mod, "load_settings", racing_load)


def test_config_created_after_the_check_is_never_replaced_without_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    racer = b"# written by a concurrent configure\nschema_version = 1\n"
    _race_in_a_config(monkeypatch, racer)
    run = _configure(tmp_path, "openai")
    assert run.code != 0
    assert run.target.read_bytes() == racer
    assert "--force" in run.err
    # No backup of the racer's file and no temp file left behind.
    assert sorted(p.name for p in run.target.parent.iterdir()) == ["config.toml"]


def _no_hard_links(monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    import os

    def no_links(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.EPERM, "hard links not supported")

    monkeypatch.setattr(os, "link", no_links)


def test_without_hard_links_configure_fails_and_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No non-atomic fallback: a plain create could expose a partial file to a concurrent reader
    # and strand it on a write error, so configure refuses and leaves the directory empty.
    _no_hard_links(monkeypatch)
    run = _configure(tmp_path, "anthropic")
    assert run.code != 0
    assert "atomically" in run.err and "--force" in run.err
    assert not run.target.exists()
    assert list(run.target.parent.iterdir()) == []


def test_without_hard_links_force_still_writes_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_hard_links(monkeypatch)
    run = _configure(tmp_path, "anthropic", force=True)
    assert run.code == 0, run.err
    assert _parsed(run.target)["plan"]["defaults"]["model"] == "anthropic:claude-opus-5-5"
    assert sorted(p.name for p in run.target.parent.iterdir()) == ["config.toml"]


def test_fresh_write_leaves_no_temp_file(tmp_path: Path) -> None:
    run = _configure(tmp_path, "anthropic")
    assert run.code == 0, run.err
    assert sorted(p.name for p in run.target.parent.iterdir()) == ["config.toml"]


# --- the XDG-resolved path load_settings reads, always printed ------------------------------------


def test_writes_to_xdg_config_home_and_prints_it(tmp_path: Path) -> None:
    run = _configure(tmp_path, "anthropic")
    expected = tmp_path / "xdg" / "centaur" / "config.toml"
    assert run.target == expected
    assert expected.exists()
    assert str(expected) in run.out


def test_without_xdg_writes_under_home_dot_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.configure import configure

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    out, err = io.StringIO(), io.StringIO()
    code = configure(
        "anthropic", url=None, api_key_command=None, force=False, env={}, out=out, err=err
    )
    assert code == 0, err.getvalue()
    expected = home / ".config" / "centaur" / "config.toml"
    assert expected.exists()
    assert expected == config.default_config_path({})
    assert str(expected) in out.getvalue()


# --- minimal file, loads cleanly, only the documented keys ----------------------------------------


@pytest.mark.parametrize("with_command", [False, True], ids=["no-command", "command"])
@pytest.mark.parametrize("choice", [*_NATIVE, "gateway"])
def test_written_config_is_minimal_and_loads(
    tmp_path: Path, choice: str, with_command: bool
) -> None:
    command = "printf tok" if with_command else None
    run = _configure(tmp_path, choice, url=_url_for(choice), api_key_command=command)
    assert run.code == 0, run.err
    settings = load_settings(run.target)
    settings.validate_models()

    doc = _parsed(run.target)
    assert set(doc) == {"schema_version", "llm", "plan", "implement", "verify", "reflect"}
    assert doc["schema_version"] == config.SCHEMA_VERSION

    llm = doc["llm"]
    expected_llm = {"backend"}
    if choice == "gateway":
        expected_llm.add("gateway")
    elif with_command:
        expected_llm.add(choice)
    assert set(llm) == expected_llm
    if choice == "gateway":
        expected_gw = {"base_url", "api_key_command"} if with_command else {"base_url"}
        assert set(llm["gateway"]) == expected_gw
    elif with_command:
        assert set(llm[choice]) == {"api_key_command"}

    assert set(doc["plan"]) == {"defaults", "reviewer"}
    assert set(doc["implement"]) == {"defaults", "reviewer"}
    assert set(doc["verify"]) == {"defaults"}
    assert set(doc["reflect"]) == {"defaults"}
    for table, sub in (*_MAIN_SLOTS, *_REVIEWER_SLOTS):
        assert set(doc[table][sub]) == {"model"}, (table, sub)

    # Comments only in the leading header block: no commented reference of other options.
    lines = run.target.read_text().splitlines()
    body_start = next(i for i, ln in enumerate(lines) if ln.strip() and not ln.startswith("#"))
    for ln in lines[body_start:]:
        assert "#" not in ln, ln


# --- key check warns (never fails, never prints the key); no network ------------------------------


@pytest.mark.parametrize("choice", [*_NATIVE, "gateway"])
def test_configure_makes_no_network_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    def no_network(*_a: object, **_k: object) -> None:
        raise AssertionError("configure must make no network call")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setenv(_KEY_ENVS[choice], "sk-present")
    run = _configure(tmp_path, choice, url=_url_for(choice))
    assert run.code == 0, run.err
    assert run.target.exists()


@pytest.mark.parametrize("choice", [*_NATIVE, "gateway"])
def test_unresolved_env_key_warns_naming_the_env_var(tmp_path: Path, choice: str) -> None:
    run = _configure(tmp_path, choice, url=_url_for(choice))
    assert run.code == 0
    assert run.target.exists()
    assert _KEY_ENVS[choice] in run.err


def test_failing_api_key_command_warns_naming_the_command(tmp_path: Path) -> None:
    run = _configure(tmp_path, "anthropic", api_key_command="exit 3")
    assert run.code == 0
    assert run.target.exists()
    assert "exit 3" in run.err


def test_failing_api_key_command_never_echoes_its_output(tmp_path: Path) -> None:
    run = _configure(tmp_path, "openai", api_key_command="echo sk-LEAKED-out; exit 4")
    assert run.code == 0
    # The command string itself is named once at most; the output is never echoed separately.
    assert (run.out + run.err).count("sk-LEAKED-out") <= 1


@pytest.mark.parametrize("choice", [*_NATIVE, "gateway"])
def test_resolved_env_key_is_never_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    sentinel = f"sk-SENTINEL-{choice}-9f8e7d"
    monkeypatch.setenv(_KEY_ENVS[choice], sentinel)
    run = _configure(tmp_path, choice, url=_url_for(choice))
    assert run.code == 0, run.err
    assert sentinel not in run.out
    assert sentinel not in run.err
    assert sentinel not in run.target.read_text()
    assert _KEY_ENVS[choice] in run.out  # reports the source, not the value


def test_resolved_command_key_is_never_printed(tmp_path: Path) -> None:
    run = _configure(tmp_path, "openrouter", api_key_command="printf 'sk-CMD'; printf 'OUT-77'")
    assert run.code == 0, run.err
    assert "sk-CMDOUT-77" not in run.out + run.err
    assert "api_key_command" in run.out


def test_configure_module_imports_no_http_client() -> None:
    import ast

    import centaur.configure as mod

    tree = ast.parse(Path(mod.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"httpx", "httpx2", "requests", "urllib3", "aiohttp", "openai"}
