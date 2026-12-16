"""Child-side model construction (``centaur.agents.model``): per-backend build + settings."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel

from centaur.agents.model import ModelTurnConfig, build_model, model_from_env, model_settings

# --- model_settings: generic thinking + cache, no max_tokens --------------------------------------


def test_none_effort_maps_to_thinking_false() -> None:
    cfg = ModelTurnConfig(model_id="anthropic:claude-opus-5-5", backend="native", thinking="none")
    assert model_settings(cfg)["thinking"] is False


@pytest.mark.parametrize("effort", ["minimal", "low", "medium", "high", "xhigh", "max"])
def test_other_efforts_pass_through(effort: Any) -> None:
    cfg = ModelTurnConfig(model_id="anthropic:claude-opus-5-5", backend="native", thinking=effort)
    assert model_settings(cfg)["thinking"] == effort


# --- gateway: effort rides as openai_reasoning_effort (the OpenAI profile drops `thinking`) ---

_GATEWAY_EFFORT_MAP = {
    "none": "none",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


@pytest.mark.parametrize(("effort", "wire"), list(_GATEWAY_EFFORT_MAP.items()))
@pytest.mark.parametrize("model_id", ["claude-opus-5-5", "gpt-5.6", "llama3:8b"])
def test_gateway_sends_mapped_openai_reasoning_effort_never_thinking(
    model_id: str, effort: Any, wire: str
) -> None:
    settings: dict[str, Any] = dict(
        model_settings(ModelTurnConfig(model_id=model_id, backend="gateway", thinking=effort))
    )
    assert settings.get("openai_reasoning_effort") == wire
    assert "thinking" not in settings
    assert settings.get("cache") is True


def test_gateway_unset_effort_sends_no_effort_but_keeps_cache_and_claude_cap() -> None:
    settings: dict[str, Any] = dict(
        model_settings(ModelTurnConfig(model_id="claude-opus-5-5", backend="gateway"))
    )
    assert "thinking" not in settings
    assert "openai_reasoning_effort" not in settings
    assert settings.get("cache") is True
    assert settings.get("max_tokens") == 128000


def test_gateway_effort_keeps_the_claude_max_tokens_cap() -> None:
    cfg = ModelTurnConfig(model_id="claude-opus-5-5", backend="gateway", thinking="high")
    assert model_settings(cfg).get("max_tokens") == 128000


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_native_never_sends_openai_reasoning_effort(effort: Any) -> None:
    for model_id in ("anthropic:claude-opus-5-5", "openai:gpt-5.6"):
        settings: dict[str, Any] = dict(
            model_settings(ModelTurnConfig(model_id=model_id, backend="native", thinking=effort))
        )
        assert "openai_reasoning_effort" not in settings
        assert settings["thinking"] == (False if effort == "none" else effort)


async def test_gateway_effort_reaches_the_outgoing_request_body() -> None:
    # End to end through pydantic-ai's request path: the OpenAI chat request carries
    # reasoning_effort (a bare-id OpenAI profile would silently drop the unified `thinking`).
    from pydantic_ai.direct import model_request
    from pydantic_ai.messages import ModelRequest

    captured: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    cfg = ModelTurnConfig(model_id="claude-opus-5-5", backend="gateway", thinking="max")
    model: Any = build_model(cfg, api_key="k", base_url="https://gw.example/v1")

    async def _create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        raise _Stop

    model.client.chat.completions.create = _create
    with pytest.raises(_Stop):
        await model_request(
            model, [ModelRequest.user_text_prompt("hi")], model_settings=model_settings(cfg)
        )
    assert captured.get("reasoning_effort") == "xhigh"


def test_unset_effort_omits_thinking_enables_cache_and_sets_no_max_tokens() -> None:
    settings = model_settings(ModelTurnConfig(model_id="llama3:8b", backend="gateway"))
    assert "thinking" not in settings
    assert settings.get("cache") is True
    assert "max_tokens" not in settings
    assert not any(key.startswith(("openai_", "anthropic_")) for key in settings)


# --- gateway Claude: max_tokens pinned to pydantic-ai's Anthropic profile output cap -------------


def test_gateway_claude_pins_max_tokens_to_the_anthropic_profile_cap() -> None:
    settings = model_settings(ModelTurnConfig(model_id="claude-opus-5-5", backend="gateway"))
    assert settings.get("max_tokens") == 128000
    assert settings.get("cache") is True


def test_gateway_non_claude_sets_no_max_tokens() -> None:
    settings = model_settings(ModelTurnConfig(model_id="llama3:8b", backend="gateway"))
    assert "max_tokens" not in settings


def test_native_claude_sets_no_max_tokens() -> None:
    cfg = ModelTurnConfig(model_id="anthropic:claude-opus-5-5", backend="native")
    assert "max_tokens" not in model_settings(cfg)


# --- turn_max_tokens: the turn's effective per-request output cap (None = unknown) --------------


@pytest.mark.parametrize(
    ("model_id", "backend", "expected"),
    [
        ("claude-opus-5-5", "gateway", 128000),
        ("llama3:8b", "gateway", None),
        ("gpt-5.6", "gateway", None),
        ("anthropic:claude-opus-5-5", "native", None),
        ("openai:gpt-5.6", "native", None),
    ],
)
def test_turn_max_tokens_matches_the_settings_cap(
    model_id: str, backend: Any, expected: int | None
) -> None:
    from centaur.agents.model import turn_max_tokens

    cfg = ModelTurnConfig(model_id=model_id, backend=backend, thinking="high")
    assert turn_max_tokens(cfg) == expected
    # One source of truth: exactly the max_tokens the turn's own ModelSettings carry.
    assert turn_max_tokens(cfg) == model_settings(cfg).get("max_tokens")


def test_descriptor_ignores_extra_payload_keys() -> None:
    cfg = ModelTurnConfig.model_validate(
        {"model_id": "openai:gpt-5.6", "backend": "native", "thinking": None, "request_limit": 3}
    )
    assert cfg.model_id == "openai:gpt-5.6"


# --- build_model: native (infer_model picks the class) -------------------------------------------


@pytest.mark.parametrize(
    ("model_id", "cls", "name"),
    [
        ("anthropic:claude-opus-5-5", AnthropicModel, "claude-opus-5-5"),
        ("openai:gpt-5.6", OpenAIResponsesModel, "gpt-5.6"),
        ("openrouter:anthropic/claude-opus-4.5", OpenRouterModel, "anthropic/claude-opus-4.5"),
    ],
)
def test_native_build_uses_infer_model_class_with_key_and_no_sdk_retries(
    model_id: str, cls: type, name: str
) -> None:
    model: Any = build_model(
        ModelTurnConfig(model_id=model_id, backend="native"), api_key="sk-test", base_url=None
    )
    assert type(model) is cls
    assert model.model_name == name
    assert model.client.api_key == "sk-test"
    assert model.client.max_retries == 0


def test_native_openrouter_targets_openrouter_api() -> None:
    model: Any = build_model(
        ModelTurnConfig(model_id="openrouter:openai/gpt-5", backend="native"),
        api_key="k",
        base_url=None,
    )
    assert "openrouter.ai" in str(model.client.base_url)


# --- build_model: gateway (always OpenAIChatModel) ------------------------------------------------


@pytest.mark.parametrize("model_id", ["claude-opus-5-5", "gpt-5.6", "llama3:8b"])
def test_gateway_build_is_always_openai_chat_at_the_base_url(model_id: str) -> None:
    model: Any = build_model(
        ModelTurnConfig(model_id=model_id, backend="gateway"),
        api_key="gw-key",
        base_url="https://litellm.example/v1",
    )
    assert type(model) is OpenAIChatModel
    assert not isinstance(model, AnthropicModel)
    assert model.model_name == model_id
    assert str(model.client.base_url).startswith("https://litellm.example/v1")
    assert model.client.api_key == "gw-key"
    assert model.client.max_retries == 0


def test_gateway_build_without_base_url_fails() -> None:
    with pytest.raises(ValueError, match="base URL"):
        build_model(
            ModelTurnConfig(model_id="claude-opus-5-5", backend="gateway"),
            api_key="k",
            base_url=None,
        )


# --- model_from_env: descriptor from the payload, key + endpoint from CENTAUR_MODEL_* env ---------


def test_model_from_env_reads_key_and_base_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CENTAUR_MODEL_KEY", "env-key")
    monkeypatch.setenv("CENTAUR_MODEL_BASE_URL", "https://gw.example/v1")
    job = {"model": {"model_id": "claude-opus-5-5", "backend": "gateway", "thinking": "none"}}
    model: Any
    model, settings = model_from_env(job)
    assert type(model) is OpenAIChatModel
    assert model.client.api_key == "env-key"
    assert settings.get("openai_reasoning_effort") == "none"
    assert "thinking" not in settings


def test_model_from_env_native_needs_no_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CENTAUR_MODEL_KEY", "env-key")
    monkeypatch.delenv("CENTAUR_MODEL_BASE_URL", raising=False)
    job = {"model": {"model_id": "anthropic:claude-opus-5-5", "backend": "native"}}
    model: Any
    model, _settings = model_from_env(job)
    assert type(model) is AnthropicModel
    assert model.client.api_key == "env-key"
