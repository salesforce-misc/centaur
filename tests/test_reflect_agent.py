from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings

from centaur.agents.reflect.agent import build_judge
from centaur.agents.reflect.types import JudgeFinding, JudgeResult

_VALID = JudgeResult(
    findings=[
        JudgeFinding(
            lever="context",
            symptom="re-read the same file five times",
            evidence="read_file(src/x.py) x5",
            turn_uuid="t-1",
            tool="centaur_implement",
            stage="implement",
        )
    ],
    mismatch=None,
)


def _build(**overrides: Any) -> Any:
    kwargs: dict[str, Any] = dict(
        model=TestModel(),
        settings=ModelSettings(),
        request_limit=10,
        soft_request_limit=8,
        warning_start=6,
        tool_retries=2,
        loop_window=10,
        loop_repeated_call_threshold=5,
        loop_repeated_result_threshold=3,
    )
    kwargs.update(overrides)
    return build_judge(**kwargs)


async def test_judge_has_no_tools_and_emits_judge_result() -> None:
    agent = _build()
    model = TestModel(custom_output_text=json.dumps(_VALID.model_dump()))
    with agent.override(model=model):
        result = await agent.run("judge this transcript")
    assert isinstance(result.output, JudgeResult)
    assert result.output.findings[0].lever == "context"
    assert result.output.findings[0].turn_uuid == "t-1"
    # The judge is a pure reader: it was offered no function tools at all.
    params = model.last_model_request_parameters
    assert params is not None
    assert params.function_tools == []


@pytest.mark.parametrize("lever", ["context", "prompt", "orchestration"])
def test_judge_finding_accepts_the_three_levers(lever: str) -> None:
    f = JudgeFinding(lever=lever, symptom="s", evidence="e", turn_uuid="t", tool="t", stage="s")  # type: ignore[arg-type]
    assert f.lever == lever
    assert f.suggestion is None


def test_judge_finding_rejects_unknown_lever() -> None:
    with pytest.raises(ValidationError):
        JudgeFinding.model_validate(
            {
                "lever": "model",
                "symptom": "s",
                "evidence": "e",
                "turn_uuid": "t",
                "tool": "centaur_plan",
                "stage": "draft",
            }
        )


def test_judge_result_round_trips_and_is_frozen() -> None:
    again = JudgeResult.model_validate(_VALID.model_dump())
    assert again == _VALID
    with pytest.raises(ValidationError):
        again.mismatch = "x"  # type: ignore[misc]


def test_judge_uses_the_given_model_settings() -> None:
    settings = ModelSettings(thinking="low", cache=True)
    agent = _build(settings=settings)
    assert agent.model_settings == settings


def test_judge_carries_the_shared_budget_stack_and_retries() -> None:
    from pydantic_ai_harness import DetectLoops, WarnNearLimits

    from centaur.agents.context import EnforceSoftLimit

    agent = _build()
    caps = agent.root_capability.capabilities
    (warn,) = [c for c in caps if isinstance(c, WarnNearLimits)]
    assert warn.max_iterations == 10
    assert warn.warning_threshold == pytest.approx(6 / 10)
    assert warn.critical_remaining_iterations == 2
    (enforce,) = [c for c in caps if isinstance(c, EnforceSoftLimit)]
    assert enforce.soft_request_limit == 8
    (loops,) = [c for c in caps if isinstance(c, DetectLoops)]
    assert (loops.window, loops.repeated_call_threshold, loops.repeated_result_threshold) == (
        10,
        5,
        3,
    )
    assert agent._max_tool_retries == 2


async def test_judge_with_the_budget_stack_still_has_no_tools_and_validates() -> None:
    agent = _build()
    model = TestModel(custom_output_text=json.dumps(_VALID.model_dump()))
    with agent.override(model=model):
        result = await agent.run("judge this transcript")
    assert result.output == _VALID
    params = model.last_model_request_parameters
    assert params is not None
    assert params.function_tools == []


class _InvalidThenValid:
    def __init__(self, invalid: int) -> None:
        self.invalid = invalid
        self.calls = 0

    def __call__(self, _messages: list[Any], _info: Any) -> Any:
        from pydantic_ai.messages import ModelResponse, TextPart

        self.calls += 1
        if self.calls <= self.invalid:
            return ModelResponse(parts=[TextPart(content='{"findings": "nope"}')])
        return ModelResponse(parts=[TextPart(content=json.dumps(_VALID.model_dump()))])


async def test_judge_retries_an_invalid_output_up_to_tool_retries() -> None:
    from pydantic_ai.models.function import FunctionModel

    body = _InvalidThenValid(invalid=2)
    agent = _build(tool_retries=2)
    with agent.override(model=FunctionModel(body)):
        result = await agent.run("judge")
    assert result.output == _VALID
    assert body.calls == 3


async def test_judge_fails_past_tool_retries_invalid_outputs() -> None:
    from pydantic_ai.exceptions import UnexpectedModelBehavior
    from pydantic_ai.models.function import FunctionModel

    body = _InvalidThenValid(invalid=3)
    agent = _build(tool_retries=2)
    with agent.override(model=FunctionModel(body)), pytest.raises(UnexpectedModelBehavior):
        await agent.run("judge")


def test_judge_system_prompt_states_its_budget() -> None:
    agent = _build()
    entries = (getattr(s, "instruction", s) for s in agent._instructions)
    text = "\n".join(s for s in entries if isinstance(s, str))
    assert text.count("<budget>") == 1
    budget = text.split("<budget>", 1)[1].split("</budget>", 1)[0]
    assert "10" in budget and "8" in budget and "6" in budget and "2" in budget
