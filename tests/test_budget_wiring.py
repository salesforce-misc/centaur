"""Every per-agent budget field reaches every agent's turn.

For each agent in :data:`centaur.config.AgentName`, a distinctive ``[tool.<role>]`` override of
EVERY :class:`centaur.config.ModelConfig` field is set, that agent's real workflow turn assembly is
driven with a capturing fake runner, and each field's probe asserts the value landed in the payload
``model`` block and/or the ``AgentTurn``. The probe and driver key sets must equal the field and
agent sets, so adding a field or an agent without wiring (and probing) it fails here.

The fake runners and fixtures are the workflow tests' own (imported as sibling modules; pytest's
default ``prepend`` import mode puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import pytest

from centaur import config, workspace
from centaur.config import (
    AgentName,
    ImplementConfig,
    LLMConfig,
    ModelConfig,
    PlanConfig,
    ReflectConfig,
    ServerSettings,
    Settings,
    VerifyConfig,
)

_MIB = 1024 * 1024

# One distinctive, valid value per ModelConfig field (none equal to any tool's fallback).
_OVERRIDE: dict[str, Any] = {
    "model": "anthropic:claude-probe-7-7",
    "reasoning": "minimal",
    "request_limit": 77,
    "request_soft_fraction": 0.55,
    "tool_retries": 7,
    "timeout_seconds": 1234.0,
    "loop_window": 13,
    "loop_repeated_call_threshold": 6,
    "loop_repeated_result_threshold": 4,
    "max_file_mib": 333,
    "model_attempts": 6,
    "model_backoff_seconds": 2.5,
}

Captured = tuple[dict[str, Any], Any]  # (payload "model" block, AgentTurn)


def _soft_and_warn() -> tuple[int, int]:
    return config.budget_points(_OVERRIDE["request_limit"], _OVERRIDE["request_soft_fraction"])


def _probe_request_soft_fraction(model: dict[str, Any], _turn: Any) -> None:
    soft, warn = _soft_and_warn()
    assert model["soft_request_limit"] == soft
    assert model["warning_start"] == warn


def _block(key: str, field: str | None = None) -> Callable[[dict[str, Any], Any], None]:
    def probe(model: dict[str, Any], _turn: Any) -> None:
        assert model[key] == _OVERRIDE[field or key]

    return probe


def _probe_timeout(model: dict[str, Any], turn: Any) -> None:
    assert turn.timeout_seconds == _OVERRIDE["timeout_seconds"]
    assert model["timeout_seconds"] == _OVERRIDE["timeout_seconds"]


def _probe_max_file_mib(_model: dict[str, Any], turn: Any) -> None:
    assert turn.max_file_size_bytes == _OVERRIDE["max_file_mib"] * _MIB


def _probe_request_limit(model: dict[str, Any], _turn: Any) -> None:
    assert model["request_limit"] == _OVERRIDE["request_limit"]


_PROBES: dict[str, Callable[[dict[str, Any], Any], None]] = {
    "model": _block("model_id", "model"),
    "reasoning": _block("thinking", "reasoning"),
    "request_limit": _probe_request_limit,
    "request_soft_fraction": _probe_request_soft_fraction,
    "tool_retries": _block("tool_retries"),
    "timeout_seconds": _probe_timeout,
    "loop_window": _block("loop_window"),
    "loop_repeated_call_threshold": _block("loop_repeated_call_threshold"),
    "loop_repeated_result_threshold": _block("loop_repeated_result_threshold"),
    "max_file_mib": _probe_max_file_mib,
    "model_attempts": _block("model_attempts"),
    "model_backoff_seconds": _block("model_backoff_seconds"),
}


def _server(tmp: Path, agent: str, override: ModelConfig | None) -> Settings:
    tool, role = agent.split(".")
    sub = {role: override} if override is not None else {}
    server = ServerSettings(
        llm=LLMConfig(),
        plan=PlanConfig(max_review_iterations=1, **(sub if tool == "plan" else {})),
        implement=ImplementConfig(max_review_loops=2, **(sub if tool == "implement" else {})),
        verify=VerifyConfig(**(sub if tool == "verify" else {})),
        reflect=ReflectConfig(max_judged_turns=1, **(sub if tool == "reflect" else {})),
        context_repos=[],
        state_dir=str(tmp / "state"),
    )
    return Settings(path=tmp / "config.toml", server=server)


def _model_env(mp: pytest.MonkeyPatch) -> None:
    from _model_turn import forbid_parent_model, set_model_env

    set_model_env(mp)
    forbid_parent_model(mp)


def _drive_plan(tmp: Path, settings: Settings, role: str, mp: pytest.MonkeyPatch) -> Captured:
    import test_plan_workflow as tp

    target = tmp / "target-checkout"
    target.mkdir(exist_ok=True)
    mp.setattr(
        workspace,
        "create_worktree",
        lambda remote, **_kw: workspace.Worktree(
            repo="target", mirror=target, path=target, branch="", head_sha="abc1234"
        ),
    )
    mp.setattr(workspace, "remove_worktree", lambda _wt: None)
    mp.setattr(workspace, "default_branch", lambda _m: "main")
    mp.setattr(workspace, "remote_default_branch", lambda _r, **_kw: "main")
    runner = tp.FakeRunner(review_verdicts=["approve"])
    asyncio.run(tp._run(settings, tp._draft_state(), runner))
    mode = "review" if role == "reviewer" else "draft"
    (i,) = [n for n, p in enumerate(runner.payloads) if p["mode"] == mode]
    return runner.payloads[i]["model"], runner.turns[i]


def _drive_implement(tmp: Path, settings: Settings, role: str, _mp: pytest.MonkeyPatch) -> Captured:
    import test_implement_workflow as ti

    remote = ti._init_origin(tmp / "origin")
    runner = ti.RecordingRunner(
        review_verdicts=["approve"], worktree=ti._session_worktree(settings, remote)
    )
    asyncio.run(ti._run(settings, ti._state(remote), runner))
    (i,) = [n for n, p in enumerate(runner.payloads) if p["stage"] == role]
    return runner.payloads[i]["model"], runner.turns[i]


def _drive_verify(tmp: Path, settings: Settings, _role: str, _mp: pytest.MonkeyPatch) -> Captured:
    import test_verify_workflow as tv
    from centaur.workflows.verify import VerifyInputs

    remote = tv._init_origin(tmp / "origin")
    runner = tv.RecordingRunner(verdict="pass")
    asyncio.run(
        tv._run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)
    )
    return runner.payloads[0]["model"], runner.turns[0]


def _drive_reflect(tmp: Path, settings: Settings, _role: str, _mp: pytest.MonkeyPatch) -> Captured:
    import test_reflect_workflow as tr

    tr._episode(settings.toollog_db)
    runner = tr.FakeJudgeRunner()
    asyncio.run(tr._reflect(settings, fast=False, gh=tr.FakeGh(), runner=runner))
    assert runner.payloads
    return runner.payloads[0]["model"], runner.turns[0]


_DRIVERS: dict[str, Callable[[Path, Settings, str, pytest.MonkeyPatch], Captured]] = {
    "plan.planner": _drive_plan,
    "plan.reviewer": _drive_plan,
    "implement.discoverer": _drive_implement,
    "implement.test_author": _drive_implement,
    "implement.implementer": _drive_implement,
    "implement.reviewer": _drive_implement,
    "verify.verifier": _drive_verify,
    "reflect.judge": _drive_reflect,
}


def _capture(tmp: Path, agent: str, override: ModelConfig | None) -> tuple[Settings, Captured]:
    settings = _server(tmp, agent, override)
    mp = pytest.MonkeyPatch()
    try:
        _model_env(mp)
        return settings, _DRIVERS[agent](tmp, settings, agent.split(".")[1], mp)
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def overridden(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Captured]:
    """Lazily drive (once per agent) that agent's turn with every field overridden on its role."""
    cache: dict[str, Captured] = {}

    def get(agent: str) -> Captured:
        if agent not in cache:
            tmp = tmp_path_factory.mktemp(agent.replace(".", "_"))
            cache[agent] = _capture(tmp, agent, ModelConfig(**_OVERRIDE))[1]
        return cache[agent]

    return get


def test_probes_cover_every_model_config_field() -> None:
    assert set(_PROBES) == set(ModelConfig.model_fields)
    assert set(_OVERRIDE) == set(ModelConfig.model_fields)


def test_drivers_cover_every_agent() -> None:
    assert set(_DRIVERS) == set(get_args(AgentName))


@pytest.mark.parametrize("field", sorted(ModelConfig.model_fields))
@pytest.mark.parametrize("agent", sorted(get_args(AgentName)))
def test_role_override_of_every_field_reaches_the_turn(
    overridden: Callable[[str], Captured], agent: str, field: str
) -> None:
    model, turn = overridden(agent)
    _PROBES[field](model, turn)


# --- the fallback budget reaches the turns that used to drop it -----------------------------------


@pytest.mark.parametrize("agent", ["plan.planner", "plan.reviewer", "reflect.judge"])
def test_turn_carries_the_resolved_max_file_size_not_the_runner_default(
    tmp_path: Path, agent: str
) -> None:
    settings, (model, turn) = _capture(tmp_path, agent, None)
    rc = settings.resolved_model_config(agent)  # type: ignore[arg-type]
    assert rc.max_file_mib == 1024
    assert turn.max_file_size_bytes == 1024 * _MIB
    assert turn.max_file_size_bytes != 8 * _MIB
    # The full budget block crosses, from the one shared helper.
    assert model["request_limit"] == rc.request_limit
    assert model["soft_request_limit"] == rc.request_soft_limit
    assert model["warning_start"] == rc.warning_start
    assert model["tool_retries"] == rc.tool_retries
    assert model["loop_window"] == rc.loop_window


def test_judge_turn_carries_its_ten_eight_fallback_budget(tmp_path: Path) -> None:
    _settings, (model, _turn) = _capture(tmp_path, "reflect.judge", None)
    assert (model["request_limit"], model["soft_request_limit"]) == (10, 8)
    assert 1 <= model["warning_start"] < 8


@pytest.mark.parametrize("agent", ["plan.planner", "plan.reviewer"])
def test_plan_turns_carry_their_sixty_forty_eight_fallback_budget(
    tmp_path: Path, agent: str
) -> None:
    _settings, (model, _turn) = _capture(tmp_path, agent, None)
    assert (model["request_limit"], model["soft_request_limit"]) == (60, 48)
