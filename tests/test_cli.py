from __future__ import annotations

import pytest

from centaur import cli


def test_mcp_dispatches_to_server(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    # Patch the server entrypoint so no stdio server is started during the test.
    monkeypatch.setattr("centaur.server.main", lambda: calls.append("served"))
    cli.main(["mcp"])
    assert calls == ["served"]


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "mcp" in out
    assert "configure" in out


def test_configure_help_lists_the_choices_and_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["configure", "--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    for needle in ("anthropic", "openai", "openrouter", "gateway", "--url", "--api-key-command"):
        assert needle in out, needle
    assert "--force" in out


def test_no_subcommand_exits_nonzero() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main([])
    assert excinfo.value.code != 0


def test_unknown_subcommand_exits_nonzero() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["invalid"])
    assert excinfo.value.code != 0


def test_subcommands_are_mcp_and_configure() -> None:
    assert set(cli._COMMANDS) == {"mcp", "configure"}
