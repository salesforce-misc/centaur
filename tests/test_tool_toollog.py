"""Tool-call recording for the parent-only tools that run no model: preflight.

Each MCP tool call writes exactly one ``toollog`` row (its ``result`` is the returned payload); a
tool that runs no agent turn writes no ``turnlog`` rows. Draft/revise/approve recording lives in
test_plan_workflow.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest

try:
    from _toollog_read import recent_tools
    from centaur import toollog
except (
    ImportError
):  # pre-implementation guard: fail per-test, not at collection. Drop once shipped.
    toollog = None  # type: ignore[assignment]
from centaur.config import LLMConfig, PlanConfig, ServerSettings, Settings
from centaur.tools import preflight as preflight_tool


def _settings(tmp_path: Path) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        plan=PlanConfig(),
        context_repos=["github.com/acme/brain"],
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


def _turn_count(settings: Settings) -> int:
    from sqlalchemy import func, select

    engine = toollog.open_db(settings.toollog_db)
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(toollog.turnlog)).scalar() or 0)


async def test_preflight_records_one_ok_tool_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    report = {"ready": True, "checks": {"config": {"status": "ready"}}}

    async def fake_run_preflight(check_reasoning: bool = False) -> dict[str, object]:
        return report

    monkeypatch.setattr(preflight_tool, "run_preflight", fake_run_preflight)
    monkeypatch.setattr(preflight_tool, "load_settings", lambda: settings)

    result = await preflight_tool.centaur_preflight()
    assert result is report  # the tool returns the report unchanged

    rows = [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_preflight"]
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "ok"
    assert row["duration_ms"] is not None
    assert row["result"] == report
    # The detailed checks live in result only; attributes is not retention-managed, so the checks
    # subtree is not duplicated there.
    assert "checks" not in row["attributes"]
    assert row["attributes"].get("error") is None
    assert _turn_count(settings) == 0  # parent-only tool: no turnlog rows


async def test_preflight_records_error_tool_row_with_failed_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    report = {
        "ready": False,
        "checks": {
            "config": {"status": "ready"},
            "search": {"status": "failed", "detail": "nope"},
            "gh": {"status": "failed", "detail": "missing"},
        },
    }

    async def fake_run_preflight(check_reasoning: bool = False) -> dict[str, object]:
        return report

    monkeypatch.setattr(preflight_tool, "run_preflight", fake_run_preflight)
    monkeypatch.setattr(preflight_tool, "load_settings", lambda: settings)

    await preflight_tool.centaur_preflight()
    rows = [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_preflight"]
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert "search" in rows[0]["attributes"]["error"]
    assert "gh" in rows[0]["attributes"]["error"]
    assert rows[0]["result"] == report
    assert _turn_count(settings) == 0


async def test_preflight_config_failure_still_returns_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = {"ready": True, "checks": {}}

    async def fake_run_preflight(check_reasoning: bool = False) -> dict[str, object]:
        return report

    def boom() -> Settings:
        raise RuntimeError("config exploded")

    monkeypatch.setattr(preflight_tool, "run_preflight", fake_run_preflight)
    monkeypatch.setattr(preflight_tool, "load_settings", boom)

    result = await preflight_tool.centaur_preflight()
    assert result is report


async def test_preflight_recording_failure_never_breaks_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    report = {"ready": True, "checks": {}}

    async def fake_run_preflight(check_reasoning: bool = False) -> dict[str, object]:
        return report

    def boom(*_a: object, **_k: object) -> bool:
        raise RuntimeError("db down")

    monkeypatch.setattr(preflight_tool, "run_preflight", fake_run_preflight)
    monkeypatch.setattr(preflight_tool, "load_settings", lambda: settings)
    monkeypatch.setattr(toollog, "record_tool", boom)

    assert await preflight_tool.centaur_preflight() is report


async def test_preflight_tool_passes_check_reasoning_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    seen: list[bool] = []

    async def fake_run_preflight(check_reasoning: bool = False) -> dict[str, object]:
        seen.append(check_reasoning)
        return {"ready": True, "checks": {}}

    monkeypatch.setattr(preflight_tool, "run_preflight", fake_run_preflight)
    monkeypatch.setattr(preflight_tool, "load_settings", lambda: settings)

    await preflight_tool.centaur_preflight()
    await preflight_tool.centaur_preflight(check_reasoning=True)  # type: ignore[call-arg]
    assert seen == [False, True]
