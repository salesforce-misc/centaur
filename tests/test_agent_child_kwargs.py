"""The child-side payload -> builder-kwargs mapping: the model is built IN the child.

The payload carries only the model descriptor (``model_id``, ``backend``, ``thinking``); the key
and gateway endpoint come from ``CENTAUR_MODEL_*`` env. Each child (planner, implement/verify,
reflect) must hand its builder the model :func:`centaur.agents.model.model_from_env` builds — for
both a native provider-prefixed id and a gateway bare id — plus the generic settings.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel

from centaur.agents.implement.child import _common_kwargs

# The full budget block the parent writes (children read it strictly, no fallbacks).
_BUDGET: dict[str, Any] = {
    "request_limit": 150,
    "soft_request_limit": 120,
    "warning_start": 90,
    "tool_retries": 4,
    "timeout_seconds": 600.0,
    "loop_window": 10,
    "loop_repeated_call_threshold": 5,
    "loop_repeated_result_threshold": 3,
    "model_attempts": 3,
    "model_backoff_seconds": 1.0,
}

_NATIVE = {"model_id": "anthropic:claude-opus-5-5", "backend": "native", "thinking": "high"}
_GATEWAY = {"model_id": "claude-opus-5-5", "backend": "gateway", "thinking": "none"}
# Native carries pydantic-ai's unified ``thinking``; gateway carries ``openai_reasoning_effort``
# (the bare-id OpenAI profile drops ``thinking``), so the expected setting is (key, value).
_CASES = [
    (_NATIVE, AnthropicModel, ("thinking", "high")),
    (_GATEWAY, OpenAIChatModel, ("openai_reasoning_effort", "none")),
]


@pytest.fixture(autouse=True)
def _model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The runner sets the per-turn key (and, for gateway, the base URL) on the child env.
    monkeypatch.setenv("CENTAUR_MODEL_KEY", "sk-test")
    monkeypatch.setenv("CENTAUR_MODEL_BASE_URL", "https://gateway.example/v1")


def _assert_model(kw: dict[str, Any], cls: type, thinking: Any) -> None:
    model = kw["model"]
    assert type(model) is cls
    assert model.client.api_key == "sk-test"
    key, value = thinking
    assert kw["settings"][key] == value
    other = "openai_reasoning_effort" if key == "thinking" else "thinking"
    assert other not in kw["settings"]
    for stale in ("model_id", "base_url", "api_key", "max_tokens", "context_window"):
        assert stale not in kw


@pytest.mark.parametrize(("descriptor", "cls", "thinking"), _CASES)
def test_common_kwargs_builds_the_model_in_the_child(
    descriptor: dict[str, Any], cls: type, thinking: Any
) -> None:
    # implement and verify children share _common_kwargs, so this covers both.
    kw = _common_kwargs({"model": {**descriptor, **_BUDGET}})
    _assert_model(kw, cls, thinking)
    assert kw["request_limit"] == 150
    assert kw["soft_request_limit"] == 120
    assert kw["warning_start"] == 90


def test_gateway_model_uses_the_env_base_url() -> None:
    kw = _common_kwargs({"model": {**_GATEWAY, **_BUDGET}})
    assert str(kw["model"].client.base_url).startswith("https://gateway.example/v1")


@pytest.mark.parametrize(
    ("mode", "builder_name"), [("draft", "build_planner"), ("review", "build_plan_reviewer")]
)
@pytest.mark.parametrize(("descriptor", "cls", "thinking"), _CASES)
def test_planner_child_builds_the_model(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    builder_name: str,
    descriptor: dict[str, Any],
    cls: type,
    thinking: Any,
) -> None:
    import centaur.agents.planner.child as child

    monkeypatch.setenv("CENTAUR_TARGET_WORKTREE", "/tmp/does-not-matter")
    captured: dict[str, Any] = {}

    def _fake(**kwargs: Any) -> str:
        captured.update(kwargs)
        return "agent"

    monkeypatch.setattr(child, builder_name, _fake)
    from types import SimpleNamespace

    child._build_turn(
        {"mode": mode, "task_id": "task-1", "model": {**descriptor, **_BUDGET}},
        SimpleNamespace(instrument=None, trace_id=None),
    )
    _assert_model(captured, cls, thinking)


class _FakeOutput:
    def model_dump(self) -> dict[str, Any]:
        return {}


class _FakeResult:
    output = _FakeOutput()


class _FakeAgent:
    async def run(self, *_a: Any, **_kw: Any) -> _FakeResult:
        return _FakeResult()


def _patch_tool_less_child(monkeypatch: pytest.MonkeyPatch, module: Any, tmp_path: Any) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    @contextmanager
    def _tracing(**_kw: Any) -> Any:
        yield SimpleNamespace(instrument=None, trace_id=None)

    # The lifecycle (tracing, metrics, progress) lives in the shared harness, so patch it there.
    import centaur.agents._child as harness

    monkeypatch.setattr(harness, "agent_tracing", _tracing)
    monkeypatch.setattr(harness, "_write_metrics", lambda _r, **_kw: None)
    monkeypatch.setattr(harness, "_progress", lambda *_a, **_k: None)
    monkeypatch.setenv("CENTAUR_TURN_RESULT", str(tmp_path / "result.json"))
    monkeypatch.delenv("CENTAUR_OTLP_ENDPOINT", raising=False)


def _write_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, job: dict[str, Any]) -> None:
    import json

    path = tmp_path / "input.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    monkeypatch.setenv("CENTAUR_TURN_INPUT", str(path))


@pytest.mark.parametrize(("descriptor", "cls", "thinking"), _CASES)
async def test_reflect_child_builds_the_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    descriptor: dict[str, Any],
    cls: type,
    thinking: Any,
) -> None:
    import centaur.agents.reflect.child as child

    _patch_tool_less_child(monkeypatch, child, tmp_path)
    captured: dict[str, Any] = {}

    def _fake_build_judge(**kwargs: Any) -> _FakeAgent:
        captured.update(kwargs)
        return _FakeAgent()

    monkeypatch.setattr(child, "build_judge", _fake_build_judge)
    _write_job(
        monkeypatch,
        tmp_path,
        {"model": {**descriptor, **_BUDGET}, "turn_uuid": "t-1", "transcript": ""},
    )
    assert await child._run() == 0
    _assert_model(captured, cls, thinking)
