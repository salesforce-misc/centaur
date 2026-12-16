"""Argument validation for the centaur_land tool (checks that run before any I/O)."""

from __future__ import annotations

from pathlib import Path

import pytest

from centaur.config import ImplementConfig, LLMConfig, ServerSettings, Settings
from centaur.tools import land as land_tool


@pytest.fixture(autouse=True)
def _settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        implement=ImplementConfig(),
        state_dir=str(tmp_path / "state"),
    )
    settings = Settings(path=tmp_path / "config.toml", server=server)
    monkeypatch.setattr(land_tool, "load_settings", lambda: settings)
    return settings


async def test_requires_a_manifest() -> None:
    # land is task_id-first: without a manifest binding there is no target repo to resolve.
    with pytest.raises(ValueError, match="no manifest"):
        await land_tool.centaur_land(task_id="task-1")


async def test_rejects_bad_task_id() -> None:
    with pytest.raises(ValueError, match="task_id"):
        await land_tool.centaur_land(task_id="has space")
