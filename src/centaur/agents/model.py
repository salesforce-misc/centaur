"""Child-side model construction: turn a payload model descriptor into a pydantic-ai ``Model``.

Runs ONLY inside the sandboxed child. The parent resolves everything secret or endpoint-shaped and
hands it over as child env — ``CENTAUR_MODEL_KEY`` (the static per-turn key) and, for the gateway
backend, ``CENTAUR_MODEL_BASE_URL`` — while the payload carries only a small descriptor
(:class:`ModelTurnConfig`: ``model_id``, ``backend``, ``thinking``). The parent never builds a model
object or makes a model network call.

Two backends (selected by ``[llm].backend``, validated at config load):

- ``native``: the id is provider-prefixed (``anthropic:claude-opus-5-5``) and pydantic-ai
  ``infer_model`` picks the model class from the prefix (``AnthropicModel``,
  ``OpenAIResponsesModel``, ``OpenRouterModel``). centaur only injects a pre-built provider per case
  so the key comes from the env and the SDK's own retries are off.
- ``gateway``: the id is bare and the model is ALWAYS an ``OpenAIChatModel`` at the one base URL
  (``/chat/completions``), whatever the underlying model — never an ``AnthropicModel``. pydantic-ai
  infers an OpenAI profile for the bare id, which drops the unified ``thinking`` setting, so this
  backend sends the effort as the provider-specific ``openai_reasoning_effort`` instead.

Every SDK client is built with ``max_retries=0`` (the one retry layer is
:class:`~centaur.agents.retry.TransientRetryModel`) and with no custom HTTP transport, so the
sandbox's env proxy settings still apply. All model metadata (context window, max output, thinking
and cache support) comes from pydantic-ai's resolved profile; nothing is stored here.

Structured output is produced via ``PromptedOutput`` (the schema rides in the prompt) rather than a
forced ``tool_choice``, which some OpenAI-compatible backends reject for Claude models.
"""

from __future__ import annotations

import os
from typing import Any

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from openai.types.shared import ReasoningEffort as OpenAIReasoningEffort
from pydantic import BaseModel, ConfigDict
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.providers import Provider
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.settings import ModelSettings

from centaur.config import LLMBackend, ReasoningEffort

# Child env the parent sets for a turn (see ``sandbox/runner.py``); never part of the payload.
MODEL_KEY_ENV = "CENTAUR_MODEL_KEY"
MODEL_BASE_URL_ENV = "CENTAUR_MODEL_BASE_URL"
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# centaur effort -> the gateway's ``openai_reasoning_effort``, mirroring pydantic-ai's
# ``OPENAI_REASONING_EFFORT_MAP`` (``max`` has no wider OpenAI-compatible value than ``xhigh``).
_OPENAI_REASONING_EFFORT: dict[ReasoningEffort, OpenAIReasoningEffort] = {
    "none": "none",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


class ModelTurnConfig(BaseModel):
    """The payload's model descriptor (``job["model"]``); other payload keys are ignored."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    model_id: str
    backend: LLMBackend
    thinking: ReasoningEffort | None = None


def _native_provider(name: str, api_key: str) -> Provider[Any]:
    """The provider for a native prefix, with the env key and SDK retries off.

    Built per case: ``OpenRouterProvider`` takes no ``base_url`` kwarg, so its client is built here
    pointed at OpenRouter's API. Adding a provider is one entry in config's provider maps plus a
    case here.
    """
    if name == "anthropic":
        return AnthropicProvider(anthropic_client=AsyncAnthropic(api_key=api_key, max_retries=0))
    if name == "openai":
        return OpenAIProvider(openai_client=AsyncOpenAI(api_key=api_key, max_retries=0))
    if name == "openrouter":
        return OpenRouterProvider(
            openai_client=AsyncOpenAI(base_url=_OPENROUTER_BASE_URL, api_key=api_key, max_retries=0)
        )
    raise ValueError(f"unsupported model provider {name!r}")


def build_model(cfg: ModelTurnConfig, *, api_key: str, base_url: str | None) -> Model:
    """Build the turn's model for ``cfg.backend`` (see the module docstring)."""
    if cfg.backend == "gateway":
        if not base_url:
            raise ValueError("the gateway backend needs a base URL")
        client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        return OpenAIChatModel(cfg.model_id, provider=OpenAIProvider(openai_client=client))
    return infer_model(cfg.model_id, provider_factory=lambda name: _native_provider(name, api_key))


def _claude_max_output_tokens(model_id: str) -> int | None:
    """The Anthropic profile's output-token cap for a bare Claude id, else None (no network call).

    A gateway turn goes through ``OpenAIChatModel``, whose profile carries no output budget, so a
    long Claude structured output would be cut at the gateway's small default. pydantic-ai's
    Anthropic profile knows the model's real cap.
    """
    if not model_id.startswith("claude"):
        return None
    profile = anthropic_model_profile(model_id)
    cap = profile.get("anthropic_max_output_tokens") if profile is not None else None
    return cap if isinstance(cap, int) else None


def model_settings(cfg: ModelTurnConfig) -> ModelSettings:
    """The turn's model settings: the reasoning effort + prompt caching (+ a gateway Claude cap).

    native: the effort is pydantic-ai's unified ``thinking`` — centaur's ``none`` maps to
    ``thinking=False`` (pydantic-ai has no ``none`` level) and the other efforts pass through.
    gateway: the effort is ``openai_reasoning_effort`` (``max`` -> ``xhigh``), because the
    bare-id OpenAI profile has no thinking support and would silently drop ``thinking``; the
    provider-specific setting is honored regardless of the profile. An unset effort sends neither
    (the model's default). ``cache`` enables library-managed prompt caching, which the framework
    drops where unsupported. ``max_tokens`` is set ONLY for a Claude id on the gateway backend,
    pinned to the Anthropic profile's output cap; native backends leave it to the provider's
    profile.
    """
    if cfg.backend == "gateway":
        gateway = OpenAIChatModelSettings(cache=True)
        if cfg.thinking is not None:
            gateway["openai_reasoning_effort"] = _OPENAI_REASONING_EFFORT[cfg.thinking]
        if (cap := _claude_max_output_tokens(cfg.model_id)) is not None:
            gateway["max_tokens"] = cap
        return gateway
    settings = ModelSettings(cache=True)
    if cfg.thinking == "none":
        settings["thinking"] = False
    elif cfg.thinking is not None:
        settings["thinking"] = cfg.thinking
    return settings


def turn_max_tokens(cfg: ModelTurnConfig) -> int | None:
    """The turn's effective per-request output cap: the ``max_tokens`` its ModelSettings carry.

    None when the settings leave it unset (native backends, non-Claude gateway ids): the cap is then
    the provider's own and unknown here. Pure, no network.
    """
    cap = model_settings(cfg).get("max_tokens")
    return cap if isinstance(cap, int) else None


def model_from_env(job: dict[str, Any]) -> tuple[Model, ModelSettings]:
    """The child's model + settings from the payload descriptor and ``CENTAUR_MODEL_*`` env."""
    cfg = ModelTurnConfig.model_validate(job["model"])
    model = build_model(
        cfg,
        api_key=os.environ[MODEL_KEY_ENV],
        base_url=os.environ.get(MODEL_BASE_URL_ENV) or None,
    )
    return model, model_settings(cfg)
