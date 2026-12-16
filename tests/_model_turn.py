"""Test-only helpers for the parent-side model turn (descriptor + child env, no parent model).

Shared by the plan/implement/verify/reflect workflow tests: set a provider key in the env (model
keys are env-only), forbid any parent-side model construction or client, assert the payload's
``model`` dict carries only the descriptor (never an endpoint, key or a limit), and spy on the
``derived_hosts`` handed to ``policy.describe`` / ``toollog.sandbox_attributes``. Tests import it as
a sibling module (pytest's default ``prepend`` import mode puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

from typing import Any

import pytest

from centaur import toollog
from centaur.config import ResolvedSandboxPolicy, Settings

MODEL_KEY = "sk-ant-test"
_KEY_ENVS = ("LLM_GATEWAY_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
# Keys that must never ride in the payload's ``model`` dict: the endpoint/key (child env only) and
# the retired parent-probed limits (pydantic-ai resolves window + output budget in the child).
FORBIDDEN_MODEL_KEYS = frozenset(
    {
        "base_url",
        "api_key",
        "model_api_key",
        "model_base_url",
        "headers",
        "max_tokens",
        "context_window",
        "compaction_trigger_tokens",
        "tool_output_cap_tokens",
        "reasoning_effort",
    }
)


def set_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start from a clean model env with only the default (anthropic) provider key set."""
    for var in _KEY_ENVS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", MODEL_KEY)


def forbid_parent_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if the parent builds a model object or a provider SDK client."""
    import anthropic
    import openai
    import pydantic_ai.models

    # Import the child model module BEFORE patching: its provider imports build import-time type
    # aliases over the real SDK classes (``AsyncAnthropic | ...``), which a stub function breaks.
    try:
        import centaur.agents.model as child_model
    except ImportError:
        child_model = None

    def _no(*_a: object, **_k: object) -> Any:
        raise AssertionError("the parent must not build a model or make a model network call")

    monkeypatch.setattr(pydantic_ai.models, "infer_model", _no)
    monkeypatch.setattr(openai, "AsyncOpenAI", _no)
    monkeypatch.setattr(anthropic, "AsyncAnthropic", _no)
    if child_model is not None:
        monkeypatch.setattr(child_model, "build_model", _no)
        monkeypatch.setattr(child_model, "model_from_env", _no)


def assert_model_turn(payload: dict[str, Any], turn: Any, settings: Settings, agent: str) -> None:
    """The payload carries only the descriptor; the key + endpoint sit on the AgentTurn."""
    mt = settings.model_turn(agent)  # type: ignore[arg-type]
    model = payload["model"]
    assert {k: model[k] for k in ("model_id", "backend", "thinking")} == mt.descriptor
    assert model["model_id"] == settings.agent_model(agent)  # type: ignore[arg-type]
    leaked = FORBIDDEN_MODEL_KEYS & set(model)
    assert not leaked, f"payload model dict leaks {sorted(leaked)}"
    assert MODEL_KEY not in repr(payload)
    assert turn.model_api_key == mt.api_key
    assert turn.model_base_url == mt.base_url


def spy_derived_hosts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[str, ...]]]:
    """Record every ``derived_hosts`` passed to ``policy.describe`` / ``sandbox_attributes``."""
    seen: list[tuple[str, tuple[str, ...]]] = []
    real_describe = ResolvedSandboxPolicy.describe
    real_attrs = toollog.sandbox_attributes

    def _describe(self: ResolvedSandboxPolicy, **kwargs: Any) -> str:
        seen.append(("describe", tuple(kwargs.get("derived_hosts", ()))))
        return real_describe(self, **kwargs)

    def _attrs(policy: Any, **kwargs: Any) -> Any:
        seen.append(("sandbox_attributes", tuple(kwargs.get("derived_hosts", ()))))
        return real_attrs(policy, **kwargs)

    monkeypatch.setattr(ResolvedSandboxPolicy, "describe", _describe)
    monkeypatch.setattr(toollog, "sandbox_attributes", _attrs)
    return seen
