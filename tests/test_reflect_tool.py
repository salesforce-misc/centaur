from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from centaur.agents.reflect.types import ReflectReport
from centaur.config import LLMConfig, ServerSettings, Settings
from centaur.tools import reflect as reflect_tool
from centaur.tools.reflect import centaur_reflect

TARGET = "git@github.com:acme/foo.git"


@pytest.fixture
def captured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    server = ServerSettings(llm=LLMConfig(), state_dir=str(tmp_path / "state"))
    settings = Settings(path=tmp_path / "config.toml", server=server)
    monkeypatch.setattr(reflect_tool, "load_settings", lambda: settings)
    seen: dict[str, Any] = {}

    async def fake_run_reflect(*args: Any, **kwargs: Any) -> ReflectReport:
        seen["args"] = args
        seen["kwargs"] = kwargs
        fast = kwargs.get("fast")
        if fast is None:
            fast = next(
                (getattr(a, "fast") for a in args if hasattr(a, "fast")),  # noqa: B009
                None,
            )
        seen["fast"] = fast
        return ReflectReport(task_id="task-7", repo_key="acme__foo", fast=bool(fast))

    monkeypatch.setattr(reflect_tool, "run_reflect", fake_run_reflect)
    return seen


async def test_rejects_bad_task_id(captured: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        await centaur_reflect(task_id="has space", target_repo=TARGET)
    assert "args" not in captured


@pytest.mark.parametrize("fast", [True, False])
async def test_passes_fast_and_returns_report_dict(captured: dict[str, Any], fast: bool) -> None:
    out = await centaur_reflect(task_id="task-7", target_repo=TARGET, fast=fast)
    assert captured["fast"] is fast
    assert isinstance(out, dict)
    report = ReflectReport.model_validate(out)
    assert report.task_id == "task-7"
    assert report.repo_key == "acme__foo"
    assert report.fast is fast
    assert set(out) == set(ReflectReport.model_fields)


async def test_fast_defaults_to_false(captured: dict[str, Any]) -> None:
    await centaur_reflect(task_id="task-7", target_repo=TARGET)
    assert captured["fast"] is False
