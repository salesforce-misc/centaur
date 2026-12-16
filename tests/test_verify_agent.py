from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings

from centaur.agents.verify.agent import build_verifier

pytestmark = pytest.mark.filterwarnings("ignore:Using in-memory token storage")

_COMMON: dict[str, Any] = {
    "model": TestModel(),
    "settings": ModelSettings(),
    "request_limit": 50,
    "soft_request_limit": 40,
    "warning_start": 30,
    "tool_retries": 1,
    "loop_window": 10,
    "loop_repeated_call_threshold": 5,
    "loop_repeated_result_threshold": 3,
    "instrument": None,
}


def _instructions(agent: Any) -> list[str]:
    return [getattr(si, "instruction", si) for si in agent._instructions]


def test_verifier_pins_repo_guide_in_instructions(tmp_path: Path) -> None:
    # verify runs the repo's checks over a long turn; the guide (its entry points) must stay in the
    # pinned system prompt so compaction cannot drop it mid-run. It is a separate instruction entry.
    from centaur.agents.prompting import repo_guide_section

    guide = repo_guide_section("SUMMARY-VERIFY orientation\n- [test] unit: `pytest` (src/**)")
    agent = build_verifier(
        worktree=tmp_path,
        shell_env={},
        pinned=[guide],
        **_COMMON,
    )
    instrs = _instructions(agent)
    assert len(instrs) >= 2
    assert instrs[-1] == guide
    assert instrs[-1].startswith("<repo_guide>")


def test_verifier_without_guide_has_only_base_instruction(tmp_path: Path) -> None:
    agent = build_verifier(worktree=tmp_path, shell_env={}, **_COMMON)
    assert not any("<repo_guide>" in i for i in _instructions(agent))


def test_verifier_uses_the_given_model_settings(tmp_path: Path) -> None:
    settings = ModelSettings(thinking="medium", cache=True)
    kw = {**_COMMON, "settings": settings}
    agent = build_verifier(worktree=tmp_path, shell_env={}, **kw)
    assert agent.model_settings == settings
