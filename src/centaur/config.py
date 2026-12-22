"""Minimal configuration: a standalone centaur-specific document plus parent-side secret lookup.

Reads ``$XDG_CONFIG_HOME/centaur/config.toml`` (default ``~/.config/centaur/config.toml``). The file
is REQUIRED: ``centaur configure`` writes it (see :mod:`centaur.configure`), and a missing file is a
:class:`MissingConfigError` naming the path and that command. Every table is centaur's own, so the
document is flat — ``[llm]``, ``[plan]``, ``[sandbox]``, ... — with no ``[server.centaur]`` prefix
and no shared-globals layer to merge.

Models are reached through an explicit provider backend (``[llm].backend``: ``native`` with
provider-prefixed ids, or ``gateway`` with bare ids at one OpenAI-compatible URL). centaur keeps
only two per-provider facts — the env var holding the provider's key and the egress host the sandbox
must allow for it; all model metadata comes from pydantic-ai.

Secrets are never declared or stored in the document. A model-provider key is read ONLY from its
environment variable (``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``, ``OPENROUTER_API_KEY``, or
``LLM_GATEWAY_API_KEY`` for the gateway backend), or from the stdout of that provider's optional
``[llm.<provider>].api_key_command`` (``[llm.gateway].api_key_command`` for the gateway) helper run
in the parent; there is no other secret source. All of this
resolution is deterministic parent code; the sandboxed agent never
resolves, is handed, or is required to handle a secret — the child gets only a static per-turn
key in its env.

The parent stages credential-free build settings in per-turn scratch. The proxy adds registry
credentials to allowed downloads. See ``sandbox/buildenv`` and ``sandbox/runner.py``.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

# The MCP server's name (FastMCP registration + telemetry); a fixed code constant, not config.
SERVER_NAME = "centaur"
SCHEMA_VERSION = 1
# Default tokio worker threads per nono proxy (``[sandbox].proxy_worker_threads``).
DEFAULT_PROXY_WORKER_THREADS = 4

# The reasoning/thinking effort values an agent may run with. A typo is rejected at config load.
# The child sends it as pydantic-ai's generic ``thinking`` setting on the native backend
# (``none`` -> ``False``, the rest pass through) and as ``openai_reasoning_effort`` on the gateway
# backend, whose OpenAI profile drops ``thinking`` (see ``centaur.agents.model.model_settings``).
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
# The agents that run a model turn, identified by a stable dotted ``tool.role`` key, where ``role``
# is an agent-role noun. Each resolves its full per-turn config (model + reasoning + execution
# budgets) through the nested ``[tool.defaults]`` + ``[tool.<role>]`` tables (see
# :meth:`Settings.resolved_model_config`).
AgentName = Literal[
    "plan.planner",
    "plan.reviewer",
    "implement.discoverer",
    "implement.test_author",
    "implement.implementer",
    "implement.reviewer",
    "verify.verifier",
    "reflect.judge",
]

# Each agent's config lives at ``[<table>.defaults]`` (the tool's populated built-in config) plus a
# ``[<table>.<sub>]`` per-agent override (mostly empty = inherit); a dotted :data:`AgentName` names
# ``(table, sub)``. Every tool has both, so a single-agent tool still has one named sub-agent.
_AGENT_TABLES: dict[AgentName, tuple[str, str]] = {
    "plan.planner": ("plan", "planner"),
    "plan.reviewer": ("plan", "reviewer"),
    "implement.discoverer": ("implement", "discoverer"),
    "implement.test_author": ("implement", "test_author"),
    "implement.implementer": ("implement", "implementer"),
    "implement.reviewer": ("implement", "reviewer"),
    "verify.verifier": ("verify", "verifier"),
    "reflect.judge": ("reflect", "judge"),
}

# Per-agent built-in MODEL fallback, applied BELOW an explicit ``[tool].defaults.model`` (see
# :meth:`Settings.agent_model`). The review agents run a cheaper model than their tool's authoring
# default: the plan and implement reviewers check work against the code, they do not author. This is
# a fallback, NOT an override: an operator who sets ``[plan.defaults].model`` wins over it (the
# reviewer follows the configured tool model unless they also set ``[plan.reviewer].model``), and
# setting only ``[plan.reviewer].reasoning`` never silently changes the model. Agents absent here
# fall through to the tool's ``defaults.model``.
_BUILTIN_AGENT_MODEL: dict[AgentName, str] = {
    "plan.reviewer": "anthropic:claude-sonnet-5-5",
    "implement.reviewer": "anthropic:claude-sonnet-5-5",
}

# Shared magnitudes the implement and verify coder/reviewer turns start from. Factored out so the
# two tools begin identical (same tuned budgets) but remain independently tunable per-tool.
_CODER_REQUEST_LIMIT = 200
_CODER_TOOL_RETRIES = 4
# 2h wall clock: heavy test-authoring and implement turns on large repos can run well past 30
# minutes. Both implement and verify start from this baseline, so both get the longer ceiling; each
# stays tunable per-tool.
_CODER_TIMEOUT_SECONDS = 7200.0
_CODER_MAX_FILE_MIB = 1024
# Loop-detection (DetectLoops) defaults shared by the code-reasoning tools (plan/implement/verify).
_LOOP_WINDOW = 10
_LOOP_REPEATED_CALL_THRESHOLD = 5
_LOOP_REPEATED_RESULT_THRESHOLD = 3
# Transient model-request retry policy shared by EVERY tool's baseline (one built-in default): total
# attempts per model request (the first included) and the base of the jittered exponential backoff.
# See ``centaur.agents.retry.TransientRetryModel``.
_MODEL_ATTEMPTS = 4
_MODEL_BACKOFF_SECONDS = 2.0
# Every tool's soft limit as a fraction of its hard ``request_limit`` (see :func:`budget_points`):
# 20% of every budget is kept for finishing after the exploration tools are withdrawn.
_SOFT_FRACTION = 0.8
# Where the remaining-request warnings start, as a fraction of the soft limit: ahead of the tool
# withdrawal, so an agent is warned before its tools go. Internal, not a config key.
_WARN_LEAD_FRACTION = 0.75


def budget_points(request_limit: int, soft_fraction: float) -> tuple[int, int]:
    """``(soft_limit, warning_start)`` for a hard ``request_limit`` and a soft fraction.

    The ONE derivation of an agent's budget points (config, payload, prompt and capabilities all
    read it): ``soft = min(hard - 1, max(1, floor(hard * fraction)))`` keeps at least one request
    before tool withdrawal and one after it, and warnings start at ``floor(soft * 0.75)`` (at least
    1), so ``1 <= warning_start <= soft <= hard - 1``.
    """
    soft = min(request_limit - 1, max(1, math.floor(request_limit * soft_fraction)))
    warn = max(1, math.floor(soft * _WARN_LEAD_FRACTION))
    return soft, warn


class ConfigError(ValueError):
    """The configuration document is missing, malformed, or incomplete."""


class MissingConfigError(ConfigError):
    """No config file exists at the resolved path (``centaur configure`` writes one)."""


# The one pointer every missing/invalid-config error carries.
CONFIGURE_HINT = "run `centaur configure {anthropic,openai,openrouter,gateway}`"


class SecretNotFoundError(ConfigError):
    """A secret has no value in its source (a provider's env var or api_key_command output)."""


# The two model transports (see :class:`LLMConfig`). ``native`` talks to each provider directly via
# a provider-prefixed id; ``gateway`` sends bare ids to one OpenAI-compatible base URL.
LLMBackend = Literal["native", "gateway"]

# The ONLY per-provider data centaur keeps; everything else about a model (class, context window,
# reasoning support, max output) comes from pydantic-ai's ``infer_model`` + resolved profile.
# Provider -> the env var holding its secret (read parent-side only, see
# :meth:`Settings.model_api_key`). ``gateway`` is the gateway backend's single credential.
_PROVIDER_SECRETS: dict[str, str] = {
    "gateway": "LLM_GATEWAY_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
# Provider -> the egress host a sandboxed turn needs to reach it. The gateway host is derived from
# the resolved gateway URL (:attr:`Settings.gateway_url`).
_PROVIDER_HOSTS: dict[str, str] = {
    "anthropic": "api.anthropic.com",
    "openai": "api.openai.com",
    "openrouter": "openrouter.ai",
}
_NATIVE_PROVIDERS = tuple(p for p in _PROVIDER_SECRETS if p != "gateway")


def model_provider(backend: LLMBackend, model_id: str) -> str:
    """The provider a model id routes to: ``gateway`` under the gateway backend, else the prefix.

    Reads only the id's form (no lookup): a native id's provider is the text before the first
    ``:`` (empty for a bare id, which config load rejects).
    """
    if backend == "gateway":
        return "gateway"
    prefix, sep, _ = model_id.partition(":")
    return prefix if sep else ""


@dataclass(frozen=True)
class ModelTurn:
    """Everything one agent turn needs to build its model, resolved parent-side.

    ``descriptor`` crosses in the turn payload (``model_id``, ``backend``, ``thinking``);
    ``base_url`` (None for native) and ``api_key`` cross as the child's ``CENTAUR_MODEL_*`` env,
    never the payload. The parent builds no model object from this.
    """

    descriptor: dict[str, Any]
    base_url: str | None
    api_key: str


class GatewayConfig(BaseModel):
    """The ``[llm.gateway]`` table (gateway backend only): the URL and an optional key command.

    Unknown keys are rejected, so a typo fails at load instead of vanishing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(min_length=1)
    # Parent-side helper command whose stripped stdout is the gateway key (None = env var only).
    api_key_command: str | None = Field(default=None, min_length=1)


class ProviderConfig(BaseModel):
    """A native provider's table (``[llm.anthropic]`` / ``[llm.openai]`` / ``[llm.openrouter]``).

    Unknown keys are rejected, so a typo fails at load instead of vanishing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Parent-side helper command whose stripped stdout is this provider's key (None = env var only).
    api_key_command: str | None = Field(default=None, min_length=1)


class LLMConfig(BaseModel):
    """The ``[llm]`` table: the model transport, plus per-provider sub-tables.

    ``backend`` selects the transport explicitly (never inferred from which secret is present):

    - ``native`` (default): model ids are provider-prefixed (``anthropic:claude-opus-5-5``) and the
      sandboxed child builds the model with pydantic-ai ``infer_model``. Optional
      ``[llm.anthropic]`` / ``[llm.openai]`` / ``[llm.openrouter]`` tables hold that provider's
      ``api_key_command``; ``[llm.gateway]`` is rejected.
    - ``gateway``: model ids are bare (``claude-opus-5-5``) and every model is an OpenAI-compatible
      chat model at ``[llm.gateway].base_url`` (LiteLLM, Ollama, a self-hosted gateway). The table
      is required; provider tables are rejected.

    Per-agent model choices and budgets live in their own tables (``[plan]``); the id form is
    validated against the backend at load (:meth:`Settings.validate_models`).
    ``default_reasoning`` is the one model-behaviour knob here: the reasoning effort every agent
    inherits unless a tool- or agent-level ``reasoning`` overrides it (see
    :meth:`Settings.effective_reasoning`).

    ``api_key_command`` (optional, per provider table) is a shell command the PARENT runs to obtain
    that provider's API key (its stripped stdout), instead of reading its env var — e.g. a secret
    store lookup or a credential helper. It is a command string, not a secret, so it lives here. It
    never runs in the sandbox; the child only receives the resolved per-turn key. Each provider
    resolves its own key (see :meth:`key_command` / :meth:`Settings.model_api_key`).

    Unknown keys are ignored, but a table that does not match the backend is REJECTED, naming the
    key, so a leftover never vanishes and resurfaces as a misleading missing-key error.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    backend: LLMBackend = "native"
    # Reasoning effort inherited by every agent that does not set its own. None = send none (the
    # model uses its own default thinking).
    default_reasoning: ReasoningEffort | None = None
    gateway: GatewayConfig | None = None
    anthropic: ProviderConfig | None = None
    openai: ProviderConfig | None = None
    openrouter: ProviderConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_mismatched_keys(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        backend = data.get("backend", "native")
        if backend == "gateway":
            for provider in _NATIVE_PROVIDERS:
                if data.get(provider) is not None:
                    raise ValueError(
                        f'[llm.{provider}] is not allowed with backend = "gateway"; the gateway '
                        "key command lives in [llm.gateway].api_key_command"
                    )
            if data.get("gateway") is None:
                raise ValueError('backend = "gateway" needs an [llm.gateway] table with base_url')
        elif data.get("gateway") is not None:
            raise ValueError(
                f'[llm.gateway] is only allowed with backend = "gateway" (backend is {backend!r})'
            )
        return data

    def key_command(self, provider: str) -> str | None:
        """``provider``'s ``api_key_command`` from its own table (``gateway`` included), or None."""
        table = getattr(self, provider, None) if provider in _PROVIDER_SECRETS else None
        if isinstance(table, GatewayConfig | ProviderConfig):
            return table.api_key_command
        return None


class ModelConfig(BaseModel):
    """One agent's full per-turn config: model + reasoning + execution budgets.

    The SAME shape fills two roles uniformly across every tool (see :class:`PlanConfig` etc.): a
    tool's ``[tool.defaults]`` sub-table holds that tool's POPULATED built-in config (non-None
    values), and a per-agent ``[tool.<role>]`` sub-table holds OVERRIDES (mostly ``None`` = inherit
    the tool default). Resolution is field-by-field:
    ``[tool.role].field`` (if set) -> ``[tool.defaults].field`` (if set) -> ``None``; ``reasoning``
    additionally falls back to ``[llm].default_reasoning`` (see
    :meth:`Settings.resolved_model_config` / :meth:`Settings.effective_reasoning`). Because a field
    is optional-for-inherit, each bound is validated only when the field is set (``None`` always
    passes). Every tool's baseline populates every field except ``reasoning``, so every agent
    resolves a concrete value for each.

    Every field applies to EVERY agent through one shared path (:meth:`Settings.turn_budget`):
    ``max_file_mib`` is every turn's RLIMIT_FSIZE (no turn ignores it, read-only and tool-less
    ones included), ``tool_retries`` every agent's pydantic-ai ``retries`` (tool and
    output-validation retries), and the soft limit + loop settings drive every agent's budget
    warnings, tool withdrawal and loop detection. There are no zero or uncapped limits:
    ``request_limit`` is at least 2 and the soft limit is DERIVED from ``request_soft_fraction``
    (strictly between 0 and 1) by :func:`budget_points`, so changing the hard limit moves the soft
    limit with it. ``model_attempts`` / ``model_backoff_seconds`` set the transient model-request
    retry policy (``model_attempts = 1`` is a single attempt, no retry).
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    # None = inherit the tool default, then the built-in default for the tool (always populated).
    model: str | None = None
    # None = inherit the tool reasoning, then [llm].default_reasoning.
    reasoning: ReasoningEffort | None = None
    # Per-turn execution budgets (None = inherit); validated only when the field is set.
    # Hard request cap: at least 2, so there is one request before tool withdrawal and one after.
    request_limit: int | None = Field(default=None, ge=2, le=2000)
    # The soft limit (exploration tools withdrawn) as a fraction of request_limit.
    request_soft_fraction: float | None = Field(default=None, gt=0.0, lt=1.0)
    tool_retries: int | None = Field(default=None, ge=1, le=20)
    timeout_seconds: float | None = Field(default=None, ge=30.0, le=7200.0)
    loop_window: int | None = Field(default=None, ge=2, le=100)
    loop_repeated_call_threshold: int | None = Field(default=None, ge=1, le=100)
    loop_repeated_result_threshold: int | None = Field(default=None, ge=1, le=100)
    # Largest single file a turn may write (RLIMIT_FSIZE), in MiB; applies to every turn.
    max_file_mib: int | None = Field(default=None, ge=8, le=16384)
    # Transient model-request retry (``agents/retry.py``): total attempts per single model request
    # (the first included; 1 = no retry) and the backoff base in seconds (delay n =
    # min(base * 2**(n-1), cap) * jitter in [0.5, 1.0]). Only timeouts, connection errors, HTTP
    # 408/429/500/502/503/504 and their in-stream equivalents are retried (a streamed request up to
    # its first event), bounded by the turn's ``timeout_seconds`` wall clock.
    # Distinct from ``tool_retries`` (pydantic-ai's ModelRetry / tool-validation cap).
    model_attempts: int | None = Field(default=None, ge=1, le=10)
    model_backoff_seconds: float | None = Field(default=None, ge=0.1, le=60.0)


def _merged_defaults(defaults: ModelConfig, baseline: ModelConfig) -> ModelConfig:
    """``defaults`` with any unset (None) field filled from ``baseline``.

    A tool's ``[tool.defaults]`` holds its POPULATED built-in config, but an operator who writes
    ``[tool.defaults]`` with only one key replaces the whole sub-table (pydantic builds it from the
    partial dict), nulling the other built-ins. So each tool merges the parsed ``defaults`` over its
    built-in baseline AFTER validation, keeping unspecified fields populated.
    """
    filled = {
        name: (getattr(defaults, name) if getattr(defaults, name) is not None else base)
        for name, base in baseline.__dict__.items()
    }
    return ModelConfig(**filled)


# Per-tool built-in ``defaults`` baselines (populated). ``default_factory`` returns these when the
# sub-table is absent; the merge validator fills them in when an operator sets ``[tool.defaults]``
# partially. The two code-reasoning tools (implement, verify) start from the same coder magnitudes.
# Every baseline populates every field except ``reasoning`` and carries the same soft fraction and
# transient-retry policy. config.py is the single home for these defaults: the sandboxed children
# read every value from the turn payload with no fallback of their own.
def _plan_defaults_baseline() -> ModelConfig:
    # 2400s planner wall clock: a grounded draft on a large repo can run well past 20 minutes.
    # 60 requests (soft 48): observed planner turns use a median 13, max 44.
    return ModelConfig(
        model="anthropic:claude-opus-5-5",
        request_limit=60,
        request_soft_fraction=_SOFT_FRACTION,
        tool_retries=_CODER_TOOL_RETRIES,
        timeout_seconds=2400.0,
        loop_window=_LOOP_WINDOW,
        loop_repeated_call_threshold=_LOOP_REPEATED_CALL_THRESHOLD,
        loop_repeated_result_threshold=_LOOP_REPEATED_RESULT_THRESHOLD,
        max_file_mib=_CODER_MAX_FILE_MIB,
        model_attempts=_MODEL_ATTEMPTS,
        model_backoff_seconds=_MODEL_BACKOFF_SECONDS,
    )


def _coder_defaults_baseline() -> ModelConfig:
    return ModelConfig(
        model="anthropic:claude-opus-5-5",
        request_limit=_CODER_REQUEST_LIMIT,
        request_soft_fraction=_SOFT_FRACTION,
        tool_retries=_CODER_TOOL_RETRIES,
        timeout_seconds=_CODER_TIMEOUT_SECONDS,
        loop_window=_LOOP_WINDOW,
        loop_repeated_call_threshold=_LOOP_REPEATED_CALL_THRESHOLD,
        loop_repeated_result_threshold=_LOOP_REPEATED_RESULT_THRESHOLD,
        max_file_mib=_CODER_MAX_FILE_MIB,
        model_attempts=_MODEL_ATTEMPTS,
        model_backoff_seconds=_MODEL_BACKOFF_SECONDS,
    )


def _judge_defaults_baseline() -> ModelConfig:
    # The tool-less judge: a small request budget (soft 8 of 10); its other fields take the coder
    # values so the judge runs the same budget/loop stack as every other agent.
    return ModelConfig(
        model="anthropic:claude-sonnet-5-5",
        request_limit=10,
        request_soft_fraction=_SOFT_FRACTION,
        tool_retries=_CODER_TOOL_RETRIES,
        timeout_seconds=300.0,
        loop_window=_LOOP_WINDOW,
        loop_repeated_call_threshold=_LOOP_REPEATED_CALL_THRESHOLD,
        loop_repeated_result_threshold=_LOOP_REPEATED_RESULT_THRESHOLD,
        max_file_mib=_CODER_MAX_FILE_MIB,
        model_attempts=_MODEL_ATTEMPTS,
        model_backoff_seconds=_MODEL_BACKOFF_SECONDS,
    )


# Each tool's BUILT-IN default model (from its baseline above), by table. Used to tell an operator's
# explicit ``[tool.defaults].model`` from the untouched built-in: a per-agent built-in model
# (``_BUILTIN_AGENT_MODEL``, e.g. the cheaper reviewer) applies only while the tool model is still
# the built-in, so an explicit tool model wins over it. Single source of truth: the baselines.
_TOOL_BUILTIN_MODEL: dict[str, str] = {
    "plan": cast("str", _plan_defaults_baseline().model),
    "implement": cast("str", _coder_defaults_baseline().model),
    "verify": cast("str", _coder_defaults_baseline().model),
    "reflect": cast("str", _judge_defaults_baseline().model),
}


@dataclass(frozen=True)
class ResolvedModelConfig:
    """One agent's fully-resolved per-turn config (per-agent override over the tool defaults).

    Produced by :meth:`Settings.resolved_model_config`. Every tool's ``defaults`` populate every
    field, so every field except ``reasoning`` is concrete for every agent (``reasoning`` is
    ``None`` when no effort is sent). Each applies to every agent, read-only and tool-less turns
    included (none ignores it). The soft limit and the warning start are DERIVED from
    ``request_limit`` and ``request_soft_fraction`` by :func:`budget_points`.
    """

    model: str
    reasoning: ReasoningEffort | None
    request_limit: int
    request_soft_fraction: float
    tool_retries: int
    timeout_seconds: float
    loop_window: int
    loop_repeated_call_threshold: int
    loop_repeated_result_threshold: int
    max_file_mib: int
    model_attempts: int
    model_backoff_seconds: float

    @property
    def request_soft_limit(self) -> int:
        """The request count at which exploration tools are withdrawn (:func:`budget_points`)."""
        return budget_points(self.request_limit, self.request_soft_fraction)[0]

    @property
    def warning_start(self) -> int:
        """The request count at which remaining-request warnings start (:func:`budget_points`)."""
        return budget_points(self.request_limit, self.request_soft_fraction)[1]


@dataclass(frozen=True)
class TurnBudget:
    """One turn's resolved budget in the two shapes a workflow hands to the sandbox.

    ``model_block`` is the payload ``model`` dict (the model descriptor plus every budget value the
    child reads strictly); ``turn_kwargs`` are the ``AgentTurn`` arguments (wall clock and
    RLIMIT_FSIZE). Built by :meth:`Settings.turn_budget`, the one path every workflow uses.
    """

    model_block: dict[str, Any]
    turn_kwargs: dict[str, Any]


class PlanConfig(BaseModel):
    """The ``[plan]`` table: the planning agents behind ``centaur_plan``.

    ``centaur_plan`` runs a sandboxed planning turn that grounds a plan in a read-only checkout of
    the target repo and returns structured ``PlanContent``, with an internal planner<->reviewer
    review loop. This table configures those turns.

    Model + reasoning + per-turn budgets all live in :class:`ModelConfig` sub-tables:
    ``[plan.defaults]`` holds the tool's populated built-in config (the planner inherits all of it),
    and each per-agent ``[plan.planner]`` / ``[plan.reviewer]`` sub-table OVERRIDES only what
    differs. The reviewer defaults to a cheaper/faster model than the planner (it checks the
    planner's work against the code, it does not author) and inherits every budget. Only the review
    loop's orchestration (``max_review_iterations``) lives on the tool table — it is not a per-agent
    model concern. NOTE: the per-call output budget and the context-compaction trigger are NOT
    configured — the output budget is pydantic-ai's provider default (capped to the model's max
    output) and the context window resolves from the model's pydantic-ai profile (see
    ``centaur.agents.context``). Reasoning effort inherits ``[llm].default_reasoning`` when unset
    and is sent as pydantic-ai's generic ``thinking`` setting. The built-in planner wall clock
    (``[plan.defaults].timeout_seconds``) is 2400s; an operator value overrides it.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    # The tool's populated built-in config (the planner inherits all of it). A per-agent sub-table
    # overrides only what it sets. A partial operator ``[plan.defaults]`` is merged over the
    # baseline in ``_fill_defaults`` so unspecified fields stay populated.
    defaults: ModelConfig = Field(default_factory=_plan_defaults_baseline)
    # Per-agent overrides (all inherit by default). The reviewer's cheaper-model default (Sonnet) is
    # NOT an override here: it is the built-in fallback in ``_BUILTIN_AGENT_MODEL``, applied only
    # BELOW an explicit ``[plan.defaults].model`` (see ``Settings.agent_model``), so configuring the
    # tool model moves the reviewer too and setting only ``[plan.reviewer].reasoning`` never flips
    # the model. The reviewer inherits every budget from ``defaults``.
    planner: ModelConfig = Field(default_factory=ModelConfig)
    reviewer: ModelConfig = Field(default_factory=ModelConfig)
    # --- Draft review loop (planner <-> reviewer), draft mode only; orchestration not per-agent ---
    # Max planner<->reviewer iterations within one draft call. On reviewer approve the plan is
    # auto-approved; on exhaustion the plan stays draft with unresolved findings recorded. 0
    # disables the loop entirely (a draft is a single planner turn).
    max_review_iterations: int = Field(default=3, ge=0, le=10)

    @model_validator(mode="after")
    def _fill_defaults(self) -> PlanConfig:
        object.__setattr__(
            self, "defaults", _merged_defaults(self.defaults, _plan_defaults_baseline())
        )
        return self


class ImplementConfig(BaseModel):
    """The ``[implement]`` table: the agents behind ``centaur_implement``.

    ``centaur_implement`` runs several sandboxed turns — a discoverer (warm + map the repo),
    (optionally) a test_author first, an implementer, and a reviewer (looped) — against a WRITABLE
    worktree with shell/test execution, under the ``[sandbox.implement]`` policy: tight by default
    (the model hosts plus whatever the operator lists in ``[sandbox.implement].egress_allow`` /
    ``loopback_ports``). The output budget and compaction window come from the model's pydantic-ai
    profile (see PlanConfig).

    Model + reasoning + per-turn budgets all live in :class:`ModelConfig` sub-tables:
    ``[implement.defaults]`` holds the tool's populated built-in config, and each per-agent
    ``[implement.discoverer]`` / ``[implement.test_author]`` / ``[implement.implementer]`` /
    ``[implement.reviewer]`` sub-table OVERRIDES only what differs. The discoverer, test_author and
    implementer inherit the defaults; the reviewer runs a cheaper model (Sonnet) for its read-only
    inner review pass and inherits every budget. Reasoning effort inherits
    ``[llm].default_reasoning`` when unset (see PlanConfig). Orchestration fields
    (``discover_cache``, ``max_review_loops``) stay on the tool table.
    ``centaur_verify`` has its OWN budgets in ``[verify]`` (it does not read this table).
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    # The tool's populated built-in config (every agent inherits it unless overridden). A partial
    # operator ``[implement.defaults]`` is merged over the baseline in ``_fill_defaults``.
    defaults: ModelConfig = Field(default_factory=_coder_defaults_baseline)
    # Per-agent overrides (all inherit by default). discoverer/test_author/implementer inherit the
    # defaults; the reviewer's cheaper-model default (Sonnet) for its read-only inner review pass is
    # NOT an override here but the built-in fallback in ``_BUILTIN_AGENT_MODEL``, applied only BELOW
    # an explicit ``[implement.defaults].model`` (see ``Settings.agent_model``), so configuring the
    # tool model moves the reviewer too. The reviewer inherits every budget from ``defaults``.
    discoverer: ModelConfig = Field(default_factory=ModelConfig)
    test_author: ModelConfig = Field(default_factory=ModelConfig)
    implementer: ModelConfig = Field(default_factory=ModelConfig)
    reviewer: ModelConfig = Field(default_factory=ModelConfig)
    # --- Orchestration (not per-agent model concerns) ---
    # Cross-task cache of the repo-stable RepoGuide (keyed by repo, in state.db's repo_guide
    # table), so a fresh task or a reconstructed session skips the expensive holistic discovery
    # and runs a cheap warmup-only turn instead. When False, always run full discovery and never
    # read/write the repo cache; the per-run `rediscover` flag is the override that forces a full
    # discovery even when enabled.
    discover_cache: bool = Field(default=True)
    # Max review -> implement correction loops before proceeding to a PR anyway (proceed-soft: the
    # unresolved findings are recorded in the PR body, never silently dropped).
    max_review_loops: int = Field(default=3, ge=0, le=10)

    @model_validator(mode="after")
    def _fill_defaults(self) -> ImplementConfig:
        object.__setattr__(
            self, "defaults", _merged_defaults(self.defaults, _coder_defaults_baseline())
        )
        return self


class VerifyConfig(BaseModel):
    """The ``[verify]`` table: the verifier agent behind ``centaur_verify``.

    verify runs the repo's OWN discovered checks and judges the change against the requirements AC.
    It has its OWN per-turn config (it does not read ``[implement]``): ``[verify.defaults]``
    holds verify's populated built-in config and ``[verify.verifier]`` overrides it. verify seeds
    the SAME magnitudes the implement coder turns use (shared module-level constants), so the two
    start identical but are independently tunable. ``model`` unset inherits the built-in (opus).
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    # verify's own populated built-in config (same coder magnitudes as implement, independently
    # tunable). The verifier inherits all of it unless overridden. A partial operator
    # ``[verify.defaults]`` is merged over the baseline in ``_fill_defaults``.
    defaults: ModelConfig = Field(default_factory=_coder_defaults_baseline)
    verifier: ModelConfig = Field(default_factory=ModelConfig)

    @model_validator(mode="after")
    def _fill_defaults(self) -> VerifyConfig:
        object.__setattr__(
            self, "defaults", _merged_defaults(self.defaults, _coder_defaults_baseline())
        )
        return self


class ReflectConfig(BaseModel):
    """The ``[reflect]`` table: the LLM judge behind ``centaur_reflect``'s full pass.

    The deterministic pass needs no configuration; the judge config bounds the judge turns (one
    tightly sandboxed, tool-less turn per judged model turn). ``[reflect.defaults]`` holds the
    judge's populated built-in config (the cheaper Sonnet, a small request limit, a short timeout,
    and the coder retries, loop settings and file cap), and ``[reflect.judge]`` overrides it. The
    judge runs the same budget stack as every agent; the tool-related pieces stay inert while it
    has no tools. Orchestration (``max_judged_turns``, ``max_transcript_tokens``) stays on the
    tool table.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    # The judge's populated built-in config (every field but reasoning). A partial operator
    # ``[reflect.defaults]`` is merged over the baseline in ``_fill_defaults``.
    defaults: ModelConfig = Field(default_factory=_judge_defaults_baseline)
    judge: ModelConfig = Field(default_factory=ModelConfig)
    # Cap on how many model turns one reflect run judges (bounds judge cost).
    max_judged_turns: int = Field(default=10, ge=1, le=200)
    # Cap, in estimated tokens (~4 chars each), on the transcript rendered for one judge turn.
    max_transcript_tokens: int = Field(default=40_000, ge=500, le=1_000_000)

    @model_validator(mode="after")
    def _fill_defaults(self) -> ReflectConfig:
        object.__setattr__(
            self, "defaults", _merged_defaults(self.defaults, _judge_defaults_baseline())
        )
        return self


class ToollogConfig(BaseModel):
    """The ``[toollog]`` table: retention for the local ``toollog.db`` (see ``centaur.toollog``).

    Only ``messagelog`` (the bulky per-message history) is retention-limited; ``toollog`` and
    ``turnlog`` rows are kept.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    # Days of messagelog rows to keep (swept when the DB is opened). 0 (the default) keeps no
    # message transcripts at all; set above 0 to opt in.
    message_retention_days: int = Field(default=0, ge=0)


class ObservabilityConfig(BaseModel):
    """The ``[observability]`` table: local Arize Phoenix tracing over OTLP/HTTP.

    When ``enabled``, a local Phoenix is assumed to already be running; sandboxed agent turns export
    spans to it. ``host``/``port`` are the Phoenix collector the child reaches over localhost
    (allow-listed through the sandbox alongside the gateway).
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    enabled: bool = False
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=6006, ge=1, le=65535)
    project_name: str = Field(default="centaur", min_length=1)


def _validate_egress_entry(entry: str) -> str:
    """Validate one egress allow-list host pattern (exact host or a leading-``*.`` wildcard).

    nono rejects bad patterns at proxy start (deep inside a turn); validating here surfaces the
    offending entry early (preflight / config load). Rules mirror nono's: a non-empty host, optional
    single leading ``*.`` wildcard, no scheme/port/path/whitespace, no bare catch-all ``*``.
    """
    value = entry.strip()
    if not value or value != entry:
        raise ValueError(f"egress host entry must not be empty or padded: {entry!r}")
    if value == "*":
        raise ValueError("egress catch-all '*' is not allowed")
    if any(c in value for c in "/ \t:") or "://" in value:
        raise ValueError(f"egress host entry must be a bare host, no scheme/port/path: {entry!r}")
    body = value[2:] if value.startswith("*.") else value
    if not body or body.startswith("*") or "." not in body:
        raise ValueError(
            f"egress host entry must be an exact domain or a leading '*.' wildcard: {entry!r}"
        )
    return value


class SandboxProfileConfig(BaseModel):
    """One sandbox profile's overlay (``[sandbox.plan]`` / ``[sandbox.implement]``).

    All three axes default empty/false so a missing profile is maximally tight; the profile overlays
    the shared ``[sandbox]`` defaults at resolution (see :meth:`ServerSettings.sandbox_policy`).
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    # Extra CONNECT hosts, ADDITIVE over the derived hosts (the model backend hosts + Phoenix) the
    # runner always allows. Editing this can never lock out a model provider.
    egress_allow: list[str] = Field(default_factory=list)
    # Loud escape hatch: open egress entirely for this profile. Recorded in the toollog and warned
    # in preflight so an allow-all run is never silent. Default off (tight).
    allow_all_egress: bool = False
    # Loopback TCP ports to allow (connect + bind). A ``0`` entry means "any ephemeral port" — what
    # an agent-started in-process server (supertest) binds; named service ports (6379 redis, 5432
    # postgres — e.g. a host-run, docker-published service the child connects to) are listed
    # explicitly. Empty (the default) = no loopback (proxy_only blocks all non-proxy sockets).
    loopback_ports: list[int] = Field(default_factory=list)

    @field_validator("egress_allow")
    @classmethod
    def _check_egress(cls, value: list[str]) -> list[str]:
        return [_validate_egress_entry(entry) for entry in value]

    @field_validator("loopback_ports")
    @classmethod
    def _check_ports(cls, value: list[int]) -> list[int]:
        for port in value:
            if not (0 <= port <= 65535):
                raise ValueError(f"loopback port out of range 0..65535: {port}")
        return value


class SandboxConfig(BaseModel):
    """The ``[sandbox]`` table: tight-by-default network/loopback policy, per runner profile.

    The top-level fields are shared defaults; ``plan`` / ``implement`` overlay per profile. The
    resolved policy drives three things from ONE source (no drift): the runner's proxy + loopback
    caps, the agent's "sandbox protocol" prompt section, and the recorded toollog attributes.

    Tight by default: plan egress is ONLY the derived hosts (the model backend hosts + Phoenix,
    added by the runner), and there is no loopback. NO artifact host is built in: a build turn that
    needs a package registry/mirror (PyPI, npm, a Maven repo) declares it in
    ``[sandbox.implement].egress_allow`` (the index URLs themselves live in ``[buildenv]``). A
    developer extends a profile as a specific run needs — e.g. ``[sandbox.implement].egress_allow``
    for ``pypi.org`` / ``files.pythonhosted.org`` / ``registry.npmjs.org`` or an internal mirror, or
    ``loopback_ports`` for a host-run service. A missed host fails loudly naming the host + the key
    to add.

    ``proxy_worker_threads`` is shared by every profile and has no per-profile overlay.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    egress_allow: list[str] = Field(default_factory=list)
    allow_all_egress: bool = False
    loopback_ports: list[int] = Field(default_factory=list)
    # Tokio worker threads per nono proxy, applied as ``TOKIO_WORKER_THREADS`` only while the
    # proxy starts. Capped because every turn is forked from the process that hosts the proxies,
    # and a CPU-count pool per proxy breaks that fork on a many-core host.
    proxy_worker_threads: int = Field(
        default=DEFAULT_PROXY_WORKER_THREADS, ge=1, le=64, strict=True
    )
    plan: SandboxProfileConfig = Field(default_factory=SandboxProfileConfig)
    implement: SandboxProfileConfig = Field(default_factory=SandboxProfileConfig)

    @field_validator("egress_allow")
    @classmethod
    def _check_egress(cls, value: list[str]) -> list[str]:
        return [_validate_egress_entry(entry) for entry in value]

    def resolve(self, profile: str) -> ResolvedSandboxPolicy:
        """Compose shared defaults + the named profile into the effective policy for a runner.

        ``egress_allow`` and ``loopback_ports`` are UNIONED (shared + profile, deduped, in order);
        ``allow_all_egress`` is OR'd. Artifact hosts (a package registry/mirror) are NOT built in:
        an operator declares the ones their build needs in ``[sandbox].egress_allow`` (or the
        profile's). Derived hosts (model backend hosts + Phoenix) are added by the runner, not here.
        The shared ``proxy_worker_threads`` is copied into every profile.
        """
        sub = getattr(self, profile)
        hosts = _dedupe([*self.egress_allow, *sub.egress_allow])
        ports = _dedupe_ints([*self.loopback_ports, *sub.loopback_ports])
        return ResolvedSandboxPolicy(
            egress_allow=tuple(hosts),
            allow_all_egress=self.allow_all_egress or sub.allow_all_egress,
            loopback_ports=tuple(ports),
            proxy_worker_threads=self.proxy_worker_threads,
        )


@dataclass(frozen=True)
class ResolvedSandboxPolicy:
    """The effective, operator-additive sandbox policy for one runner profile.

    Consumed by ``sandbox/runner.py`` (caps), the agent prompt renderer, and the toollog. Holds
    ONLY the additive layer: the runner unions in the derived hosts (the model backend hosts +
    Phoenix) that are structurally required and never configurable. ``proxy_worker_threads`` is
    applied by the runner as ``TOKIO_WORKER_THREADS`` while it starts the nono proxy.
    """

    egress_allow: tuple[str, ...] = ()
    allow_all_egress: bool = False
    loopback_ports: tuple[int, ...] = ()
    proxy_worker_threads: int = DEFAULT_PROXY_WORKER_THREADS

    def permits(self, host: str, derived_hosts: tuple[str, ...]) -> bool:
        """Whether a turn under this policy may reach ``host`` (exact or leading-``*.`` match).

        ``derived_hosts`` are the hosts the runner always allows. Same pattern rules as
        :func:`_validate_egress_entry`; always True under ``allow_all_egress``.
        """
        if self.allow_all_egress:
            return True
        host = host.lower()
        for pattern in (*derived_hosts, *self.egress_allow):
            pattern = pattern.lower()
            if pattern.startswith("*."):
                if host.endswith(pattern[1:]):
                    return True
            elif host == pattern:
                return True
        return False

    def describe(
        self,
        *,
        derived_hosts: tuple[str, ...] = (),
        deps_root: Path | None = None,
        java_home: Path | None = None,
        buildenv: BuildenvConfig | None = None,
    ) -> str:
        """Render the agent-facing "sandbox protocol" prompt section from this policy.

        One source of truth: the SAME object drives the runner caps, this prompt text, and the
        toollog, so what the agent is told can't drift from what the sandbox enforces.
        ``derived_hosts`` are the hosts the runner always allows (the model backend hosts), surfaced
        so the agent sees the full reachable set. ``deps_root`` (implement/verify) names the
        repository's persistent dependency cache the package managers are already pointed at, and
        ``java_home`` the JDK exported as ``JAVA_HOME``; without them the text omits those
        sentences. ``buildenv`` is the ``[buildenv]`` config the build env's package indexes come
        from (``None`` = all public defaults); with ``deps_root`` the text names the index and
        registry HOSTS it configures, never the full URLs, so no embedded credential leaks. The
        closing directive is the load-bearing part: when blocked, STOP and report
        the missing capability rather than improvising a workaround.
        """
        if self.allow_all_egress:
            egress = "any host (egress is open for this run)"
        else:
            hosts = _dedupe([*derived_hosts, *self.egress_allow])
            egress = ", ".join(hosts) if hosts else "nothing (no network egress)"
        if self.loopback_ports:
            parts = ["ephemeral ports" if port == 0 else str(port) for port in self.loopback_ports]
            loopback = "enabled for " + ", ".join(parts)
        else:
            loopback = "disabled"
        build_env = ""
        if deps_root is not None:
            build_env = (
                f" A persistent dependency cache for this repository is mounted read-write at "
                f"{deps_root}; package managers (uv, pip, npm, yarn, gradle, maven, cargo, go) are "
                "already pointed at it through their env vars, so do not override those cache "
                f"locations. {_describe_indexes(buildenv or BuildenvConfig())} Registry "
                "credentials are added by the network proxy for downloads, so do not configure "
                "tokens. Publishing or deploying cannot authenticate. Use the host toolchains. "
                "If a required Python, JDK or Go version is missing, report it immediately "
                "without manually installing one."
            )
            if java_home is not None:
                build_env += f" JAVA_HOME is set to the JDK at {java_home}."
        return (
            "Sandbox protocol. You run in a confined sandbox. Network egress is limited to: "
            f"{egress}. Loopback networking is {loopback}. The filesystem is limited to your "
            "workspace and a scratch dir; there is no docker, no host daemon, and no package "
            f"manager that writes outside your workspace.{build_env} "
            "Work within common development practices "
            "and these limits. If you cannot achieve the objective within this envelope, STOP and "
            "report exactly what capability is missing (e.g. 'need egress to a host', 'need a "
            "redis service on loopback') rather than improvising a workaround (downloading "
            "tarballs or prebuilt binaries from unlisted hosts, etc.). A precise 'blocked on X' is "
            "more useful than a partial result built on a workaround."
        )


def _dedupe(items: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for item in items:
        seen.setdefault(item, None)
    return list(seen)


def _url_host(url: str) -> str | None:
    """The hostname of ``url`` only (no userinfo, port or path), or None when it has none."""
    from urllib.parse import urlsplit

    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def _describe_indexes(buildenv: BuildenvConfig) -> str:
    """The prompt sentence naming the package indexes a build turn really resolves from.

    Mirrors what ``sandbox/buildenv/indexes.py`` applies from the same config, by host only.
    """
    if buildenv.pypi_index is None:
        python = (
            "uv and pip use their default index (pypi.org) unless the repository's own config "
            "sets one"
        )
    else:
        host = _url_host(buildenv.pypi_index)
        python = "uv and pip use the configured index" + (f" at {host}" if host else "")
    extras = _dedupe([h for h in map(_url_host, buildenv.pypi_extra_indexes) if h])
    if extras:
        python += ", with additional indexes at " + ", ".join(extras)
    elif buildenv.pypi_extra_indexes:
        python += ", with configured additional indexes"
    if buildenv.npm_registry is None:
        npm = "registry.npmjs.org"
    else:
        npm = _url_host(buildenv.npm_registry) or "a configured registry"
    go = ""
    if buildenv.go_proxy is not None:
        from centaur.sandbox.buildenv.indexes import _go_proxy_url

        host = _url_host(_go_proxy_url(buildenv.go_proxy))
        go = f"Go uses the module proxy at {host}. " if host else "Go uses a local module proxy. "
    return (
        f"{python}. pip follows a staged host pip.conf when there is one. npm and Corepack "
        f"default to {npm}. Scoped registries from a staged .npmrc still apply. {go}"
        "Maven uses the repositories and mirrors from the staged host settings.xml when there is "
        "one, else Maven's defaults. Gradle uses the repository's own build configuration, with no "
        "redirect. These are already set through env vars and staged config files, so do not "
        "pass a different index or registry URL."
    )


def _dedupe_ints(items: list[int]) -> list[int]:
    seen: dict[int, None] = {}
    for item in items:
        seen.setdefault(item, None)
    return list(seen)


class BuildenvConfig(BaseModel):
    """The ``[buildenv]`` table: package indexes a sandboxed build turn resolves from.

    All optional; unset means each tool's PUBLIC default (pypi.org for uv/pip, registry.npmjs.org
    for npm), the out-of-box behavior. Point these at an internal mirror if you run one (and allow
    its host in ``[sandbox.implement].egress_allow``). Userinfo in these URLs is treated as a
    credential. For literal HTTPS URLs the parent creates a Basic auth route for GET and HEAD on
    the registry path. The turn sees the URL without userinfo. Query strings, fragments and
    interpolated registry URLs are unsupported.
    Consumed by ``sandbox/buildenv/indexes.py`` and ``sandbox/buildenv/credentials.py``.

    Capability-honest per toolchain (no knob a tool cannot use): uv and pip take a primary index
    plus a list of additional indexes; npm takes exactly one default registry (its multi-repo story
    is per-scope ``@scope:registry`` in the user's ``.npmrc``, not a flat list), so there is no npm
    "extra" field. Corepack uses the same default registry. Go accepts one configured module
    proxy URL, without a fallback. Maven's repositories come from the staged ``settings.xml``.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    # Primary Python index for uv (UV_DEFAULT_INDEX) and pip (PIP_INDEX_URL). None => tool default.
    pypi_index: str | None = Field(default=None, min_length=1)
    # Additional Python indexes for uv (UV_INDEX) and pip (PIP_EXTRA_INDEX_URL). Empty => none.
    pypi_extra_indexes: list[str] = Field(default_factory=list)
    # The single npm default registry (npm_config_registry). None => registry.npmjs.org.
    npm_registry: str | None = Field(default=None, min_length=1)
    # Single Go module proxy (GOPROXY). No implicit fallback is appended.
    go_proxy: str | None = Field(default=None, min_length=1, repr=False)


# An ``[identities."<key>"]`` key: a lowercase ``host`` or ``host/org``.
_IDENTITY_KEY = re.compile(r"[a-z0-9][a-z0-9.-]*(/[a-z0-9._][a-z0-9._-]*)?")


class IdentityProfile(BaseModel):
    """One ``[identities."<host>[/<org>]"]`` table: the GitHub identity used for matching repos.

    Every field is optional; an unset one keeps today's behaviour. ``gh_token_command`` (run in the
    parent per ``gh`` call, like ``api_key_command``) supplies ``GH_TOKEN``; ``ssh_key`` or
    ``ssh_command`` (mutually exclusive) set ``GIT_SSH_COMMAND`` for network git calls;
    ``user_name``, ``user_email`` and ``signing_key`` override the parent commit's author and
    signing key (the host's ``gpg.format`` and ``commit.gpgsign`` still apply).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    gh_token_command: str | None = Field(default=None, min_length=1)
    ssh_key: str | None = Field(default=None, min_length=1)
    ssh_command: str | None = Field(default=None, min_length=1)
    user_name: str | None = Field(default=None, min_length=1)
    user_email: str | None = Field(default=None, min_length=1)
    signing_key: str | None = Field(default=None, min_length=1)

    @field_validator("*")
    @classmethod
    def _not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def _one_ssh_source(self) -> IdentityProfile:
        if self.ssh_key is not None and self.ssh_command is not None:
            raise ValueError("set ssh_key or ssh_command, not both")
        return self

    def set_fields(self) -> tuple[str, ...]:
        """The names of the fields this profile sets, in declaration order."""
        return tuple(name for name in type(self).model_fields if getattr(self, name) is not None)


class ServerSettings(BaseModel):
    """Everything this server reads from the centaur config document (flat, centaur-specific)."""

    model_config = ConfigDict(extra="ignore")

    llm: LLMConfig = Field(default_factory=LLMConfig)
    plan: PlanConfig = Field(default_factory=PlanConfig)
    implement: ImplementConfig = Field(default_factory=ImplementConfig)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    reflect: ReflectConfig = Field(default_factory=ReflectConfig)
    toollog: ToollogConfig = Field(default_factory=ToollogConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    buildenv: BuildenvConfig = Field(default_factory=BuildenvConfig)
    # Read-only reference repositories (handbooks, shared libraries, convention docs) the agents
    # may consult for grounding, distinct from the target_repo a run changes. Each entry is a clone
    # URL or a host/org/repo reference (cloned over SSH, e.g. "github.com/<org>/<repo>"),
    # shallow-cloned read-only from the parent-side mirror and mounted as an extra read root for the
    # planner/reviewer and the implement discoverer (read via their context_* tools). An entry that
    # fails to clone is skipped with a warning. Empty is fine.
    context_repos: list[str] = Field(default_factory=list)
    # Where cloned repositories and their worktrees live. Resolution is a three-tier fallback: an
    # explicit value here WINS; else the factory runs and reads $XDG_STATE_HOME/centaur; else the
    # spec default ~/.local/state/centaur. DELIBERATELY NOT written by `centaur configure`:
    # $XDG_STATE_HOME is the documented knob (and the one that cleanly separates a dev server from a
    # release install), so an in-file value that silently overrides it is a footgun we don't
    # advertise. The field stays because the test suite sets it to isolate each run's state tree,
    # and a power user can still pin a fixed non-XDG path with it.
    state_dir: str = Field(default_factory=lambda: str(default_state_dir()), min_length=1)
    # Recorded as the plan author in the stored plan's metadata.
    author: str = Field(default="centaur", min_length=1, max_length=128)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    # Per-repo GitHub identities keyed "<host>/<org>" or "<host>" (a host-wide default), matched
    # case-insensitively against a task's target_repo. Empty: every git and gh call uses the
    # inherited environment, gh's active account, ~/.ssh/config and the global gitconfig.
    identities: dict[str, IdentityProfile] = Field(default_factory=dict)

    @field_validator("identities")
    @classmethod
    def _identity_keys(cls, value: dict[str, IdentityProfile]) -> dict[str, IdentityProfile]:
        keys: dict[str, IdentityProfile] = {}
        for key, profile in value.items():
            lowered = key.lower()
            if not _IDENTITY_KEY.fullmatch(lowered):
                raise ValueError(f"identity key {key!r} must be '<host>' or '<host>/<org>'")
            if lowered in keys:
                raise ValueError(f"identity key {key!r} collides with another (case-insensitive)")
            keys[lowered] = profile
        return keys


@dataclass(frozen=True)
class Settings:
    path: Path
    server: ServerSettings

    @property
    def llm(self) -> LLMConfig:
        return self.server.llm

    @property
    def plan(self) -> PlanConfig:
        return self.server.plan

    @property
    def implement(self) -> ImplementConfig:
        return self.server.implement

    @property
    def verify(self) -> VerifyConfig:
        return self.server.verify

    @property
    def reflect(self) -> ReflectConfig:
        return self.server.reflect

    @property
    def toollog(self) -> ToollogConfig:
        return self.server.toollog

    @property
    def sandbox(self) -> SandboxConfig:
        return self.server.sandbox

    @property
    def buildenv(self) -> BuildenvConfig:
        return self.server.buildenv

    @property
    def identities(self) -> dict[str, IdentityProfile]:
        return self.server.identities

    def _agent_config(self, agent: AgentName) -> tuple[str, str, ModelConfig, ModelConfig]:
        """``(table, sub_name, defaults, override)`` for ``agent``.

        ``defaults`` is the tool's populated ``[tool.defaults]`` config and ``override`` the
        per-agent ``[tool.<sub>]`` sub-table (mostly inherit).
        """
        table, sub = _AGENT_TABLES[agent]
        tool = getattr(self.server, table)
        return (
            table,
            sub,
            cast("ModelConfig", tool.defaults),
            cast("ModelConfig", getattr(tool, sub)),
        )

    def _resolve_field(self, agent: AgentName, field: str) -> Any:
        """Resolve one field: ``[tool.role].field`` else ``[tool.defaults].field`` else None."""
        _table, _sub, defaults, override = self._agent_config(agent)
        value = getattr(override, field)
        return value if value is not None else getattr(defaults, field)

    def resolved_model_config(self, agent: AgentName) -> ResolvedModelConfig:
        """``agent``'s fully-resolved per-turn config (per-agent override over the tool defaults).

        Every non-reasoning field resolves (the tool defaults populate them), so it is concrete;
        only ``reasoning`` may be None. The soft limit and warning start are derived from the
        resolved ``request_limit`` and ``request_soft_fraction`` (:func:`budget_points`), so a
        sub-table may set one and inherit the other.
        """

        def field(name: str) -> Any:
            value = self._resolve_field(agent, name)
            assert value is not None, f"{agent}.{name} has no built-in fallback"
            return value

        return ResolvedModelConfig(
            model=self.agent_model(agent),
            reasoning=self.effective_reasoning(agent),
            request_limit=int(field("request_limit")),
            request_soft_fraction=float(field("request_soft_fraction")),
            tool_retries=int(field("tool_retries")),
            timeout_seconds=float(field("timeout_seconds")),
            loop_window=int(field("loop_window")),
            loop_repeated_call_threshold=int(field("loop_repeated_call_threshold")),
            loop_repeated_result_threshold=int(field("loop_repeated_result_threshold")),
            max_file_mib=int(field("max_file_mib")),
            model_attempts=int(field("model_attempts")),
            model_backoff_seconds=float(field("model_backoff_seconds")),
        )

    def agent_model(self, agent: AgentName) -> str:
        """The model id ``agent`` runs against (provider-prefixed for native, bare for gateway).

        Precedence: ``[tool.role].model`` (explicit per-agent override) wins; else a per-agent
        built-in (:data:`_BUILTIN_AGENT_MODEL`, e.g. the cheaper reviewer) applies ONLY while the
        tool model is still the built-in default, so an explicit ``[tool.defaults].model`` wins over
        it; else ``[tool.defaults].model`` (always populated). Keeping the built-in a fallback BELOW
        the tool model (not a reviewer override above it) means configuring the tool model moves the
        reviewer too, and setting only ``[tool.reviewer].reasoning`` never flips the model.
        """
        table, _sub, defaults, override = self._agent_config(agent)
        if override.model is not None:
            return override.model
        tool_model = cast("str", defaults.model)
        builtin = _BUILTIN_AGENT_MODEL.get(agent)
        if builtin is not None and tool_model == _TOOL_BUILTIN_MODEL[table]:
            return builtin
        return tool_model

    def _agent_reasoning(self, agent: AgentName) -> ReasoningEffort | None:
        """The effective reasoning effort for ``agent``.

        Resolves nested: ``[tool.role].reasoning`` (if set) wins, else ``[tool.defaults].reasoning``
        (if set), else ``[llm].default_reasoning``.
        """
        _table, _sub, defaults, override = self._agent_config(agent)
        if override.reasoning is not None:
            return override.reasoning
        if defaults.reasoning is not None:
            return defaults.reasoning
        return self.llm.default_reasoning

    def effective_reasoning(self, agent: AgentName) -> ReasoningEffort | None:
        """The reasoning effort ``agent`` runs with: its own, else the defaults', else the llm one.

        None when none is set (send no effort). This is the configured value, sent as pydantic-ai's
        generic ``thinking`` setting on the native backend (the framework drops it for a model
        without thinking support) and as ``openai_reasoning_effort`` on the gateway backend.
        """
        return self._agent_reasoning(agent)

    def validate_models(self) -> None:
        """Reject model ids whose form does not match ``[llm].backend`` (run by ``load_settings``).

        Checked over every agent's resolved :meth:`agent_model`, with clear messages naming the
        agent and the config key.

        native: every id provider-prefixed with a supported provider.
        gateway: a URL with a host in ``[llm.gateway].base_url``; every id bare. A gateway id
        counts as prefixed only when the text before ``:`` is a known provider, so ``name:tag``
        ids (Ollama ``llama3:8b``) stay legal.
        """
        llm = self.llm
        self.validate_backend()
        for agent in _AGENT_TABLES:
            model_id = self.agent_model(agent)
            prefix, sep, _rest = model_id.partition(":")
            if llm.backend == "native":
                if not sep or not prefix:
                    raise ConfigError(
                        f"{agent}: model {model_id!r} — model ids must be provider-prefixed under "
                        "the native backend (e.g. anthropic:claude-opus-5-5); set "
                        f'{self._model_source(agent)} or use backend = "gateway" for bare ids'
                    )
                if prefix not in _NATIVE_PROVIDERS:
                    raise ConfigError(
                        f"{agent}: model {model_id!r} has unsupported provider {prefix!r} "
                        f"(set at {self._model_source(agent)}); supported providers: "
                        f"{', '.join(_NATIVE_PROVIDERS)}"
                    )
            elif sep and prefix in _NATIVE_PROVIDERS:
                raise ConfigError(
                    f"{agent}: model {model_id!r} is provider-prefixed, but gateway model ids are "
                    f"bare (e.g. claude-opus-5-5); fix {self._model_source(agent)}"
                )

    def validate_backend(self) -> None:
        """Reject a gateway backend whose ``[llm.gateway].base_url`` has no usable host.

        Table/backend mismatches are already rejected when :class:`LLMConfig` parses.
        """
        if self.llm.backend == "gateway":
            _ = self.gateway_url  # raises when the URL is unusable

    def _model_source(self, agent: AgentName) -> str:
        """The config key supplying ``agent``'s model (for validation messages)."""
        table, sub, _defaults, override = self._agent_config(agent)
        return (
            f"[{table}.{sub}].model" if override.model is not None else f"[{table}.defaults].model"
        )

    @property
    def gateway_url(self) -> str:
        """The gateway backend's base URL: ``[llm.gateway].base_url`` (its one source).

        Raises :class:`ConfigError` when there is no ``[llm.gateway]`` table or the URL has no host.
        """
        from urllib.parse import urlparse

        if self.llm.gateway is None:
            raise ConfigError("no [llm.gateway] table: the gateway backend needs base_url there")
        url = self.llm.gateway.base_url
        if not urlparse(url).hostname:
            raise ConfigError(f"gateway URL has no host: {url!r}")
        return url

    def model_providers(self) -> tuple[str, ...]:
        """The sorted distinct providers of every configured agent model."""
        return tuple(
            sorted({model_provider(self.llm.backend, self.agent_model(a)) for a in _AGENT_TABLES})
        )

    @property
    def model_hosts(self) -> tuple[str, ...]:
        """The sandbox egress hosts the configured models need: the union of their provider hosts.

        Computed from the models actually in play (every agent's :meth:`agent_model`), so an
        all-anthropic config yields only ``api.anthropic.com``; the gateway backend yields the
        resolved gateway URL's host.
        """
        from urllib.parse import urlparse

        hosts = {
            cast("str", urlparse(self.gateway_url).hostname)
            if provider == "gateway"
            else _PROVIDER_HOSTS[provider]
            for provider in self.model_providers()
        }
        return tuple(sorted(hosts))

    def model_turn(self, agent: AgentName) -> ModelTurn:
        """The parent-resolved model descriptor + endpoint + key for one ``agent`` turn."""
        backend = self.llm.backend
        model_id = self.agent_model(agent)
        return ModelTurn(
            descriptor={
                "model_id": model_id,
                "backend": backend,
                "thinking": self.effective_reasoning(agent),
            },
            base_url=self.gateway_url if backend == "gateway" else None,
            api_key=self.model_api_key(model_provider(backend, model_id)),
        )

    def turn_budget(self, agent: AgentName, mt: ModelTurn) -> TurnBudget:
        """``agent``'s resolved budget as the payload ``model`` block + the ``AgentTurn`` kwargs.

        The ONE parent-side path from a :class:`ResolvedModelConfig` to a turn, shared by every
        workflow, so every field reaches every agent: the block carries ``mt``'s descriptor plus
        every budget value the child reads strictly (no child-side fallback); the kwargs set the
        turn's wall clock and RLIMIT_FSIZE (``max_file_mib``). ``mt`` is the turn's already-built
        :meth:`model_turn`, so the key command runs once per turn. No secret enters the block.
        """
        rc = self.resolved_model_config(agent)
        return TurnBudget(
            model_block={
                **mt.descriptor,
                "request_limit": rc.request_limit,
                "soft_request_limit": rc.request_soft_limit,
                "warning_start": rc.warning_start,
                "tool_retries": rc.tool_retries,
                "timeout_seconds": rc.timeout_seconds,
                "loop_window": rc.loop_window,
                "loop_repeated_call_threshold": rc.loop_repeated_call_threshold,
                "loop_repeated_result_threshold": rc.loop_repeated_result_threshold,
                "model_attempts": rc.model_attempts,
                "model_backoff_seconds": rc.model_backoff_seconds,
            },
            turn_kwargs={
                "timeout_seconds": rc.timeout_seconds,
                "max_file_size_bytes": rc.max_file_mib * 1024 * 1024,
            },
        )

    @property
    def context_repos(self) -> list[str]:
        return list(self.server.context_repos)

    @property
    def author(self) -> str:
        return self.server.author

    @property
    def state_dir(self) -> Path:
        return Path(self.server.state_dir).expanduser()

    @property
    def repos_dir(self) -> Path:
        return self.state_dir / "repos"

    @property
    def worktrees_dir(self) -> Path:
        return self.state_dir / "worktrees"

    @property
    def gitdirs_dir(self) -> Path:
        """Root of the parent-owned work-session git dirs (``gitdirs/<repo_key>/<task_id>``).

        Outside every sandbox write grant: implement and verify turns get a session's git dir
        read-only, so a turn cannot change the config, hooks, index or refs the parent uses.
        """
        return self.state_dir / "gitdirs"

    @property
    def deps_dir(self) -> Path:
        """Root of the persistent, centaur-owned per-repo dependency caches (``__deps__``).

        Each repo's implement/verify turns get ``__deps__/<repo_key>`` (keyed like the mirror) with
        one subdir per ecosystem; same-repo tasks share it, and no turn can write another repo's
        cache or ``__deps__`` itself. Holds no credential and no truststore (build credentials are
        proxy routes; the JDK truststore lives under ``state_dir/trust``). Never deleted by
        centaur; delete a subdir by hand to reset a broken or stale cache.
        """
        return self.state_dir / "__deps__"

    @property
    def toollog_db(self) -> Path:
        """SQLite file of the toollog/turnlog/messagelog tables (local observability)."""
        return self.state_dir / "toollog.db"

    @property
    def state_db(self) -> Path:
        """SQLite file of the durable ``manifest`` / ``repo_guide`` / ``plan`` tables (work spine).

        Separate from ``toollog.db``: this holds canonical work identity + the fixed ``base_sha``
        (set once, never advanced), the per-repo build/test guide cache, and the canonical plan
        (``content`` + approval ``status`` on one atomic row), keyed by ``task_id`` /
        ``repo_key`` / ``task_id`` respectively. Parent-only; never mounted into the sandbox.
        """
        return self.state_dir / "state.db"

    @property
    def observability(self) -> ObservabilityConfig:
        return self.server.observability

    @property
    def phoenix_endpoint(self) -> str:
        """OTLP/HTTP traces endpoint the sandboxed child exports to."""
        obs = self.server.observability
        return f"http://{obs.host}:{obs.port}/v1/traces"

    def model_api_key(self, provider: str) -> str:
        """Resolve ``provider``'s model API key: its own ``api_key_command``, else its env var.

        With ``[llm.<provider>].api_key_command`` (``[llm.gateway]`` for the gateway) set, the
        command runs HERE (the unsandboxed parent) and its stripped stdout is THIS provider's key; a
        non-zero exit, timeout or empty output raises :class:`SecretNotFoundError` naming the
        command (its output is never echoed). Otherwise the key is the provider's env var from
        :data:`_PROVIDER_SECRETS` (e.g. ``ANTHROPIC_API_KEY``).
        There is no keyring or TOML source for a model key. The sandboxed child receives the value
        only as its static per-turn ``CENTAUR_MODEL_KEY``.
        """
        var = _PROVIDER_SECRETS.get(provider)
        if var is None:
            raise ConfigError(f"unknown model provider {provider!r}")
        command = self.llm.key_command(provider)
        if command is not None:
            return run_secret_command(command, label=f"api_key_command ({command})")
        value = os.environ.get(var, "").strip()
        if not value:
            raise SecretNotFoundError(f"model API key for {provider} not found: set {var}")
        return value

    def model_key_source(self, provider: str) -> str:
        """Where ``provider``'s key comes from: ``api_key_command`` or ``env <VAR>`` (no value)."""
        if self.llm.key_command(provider) is not None:
            return "api_key_command"
        return f"env {self.model_key_env(provider)}"

    @staticmethod
    def model_key_env(provider: str) -> str:
        """The env var ``provider``'s model API key is read from (for preflight messages)."""
        return _PROVIDER_SECRETS[provider]


# Wall-clock cap on a secret command (a credential helper that hangs must not hang a tool).
_SECRET_COMMAND_TIMEOUT = 60.0


def run_secret_command(command: str, *, label: str) -> str:
    """Run the operator's secret helper in the parent; its stripped stdout is the secret.

    Used for ``api_key_command`` and an identity's ``gh_token_command``. A non-zero exit, timeout,
    launch failure or empty output raises :class:`SecretNotFoundError` naming ``label`` (and the
    exit status), never the command's output.

    ``shell=True`` is deliberate and safe here: ``command`` is a static string the operator wrote
    in their OWN config, run in the UNSANDBOXED parent as the
    operator, at the same trust level as their shell. No untrusted or remote input ever reaches it
    (it is never built from a model, a payload, or any network data), so there is no
    command-injection boundary to cross. The shell is intended: a credential helper is commonly a
    pipeline (``helper | jq -r .token``) or uses quoting/sequencing, which argv execution would not
    support.
    (A SAST scan flags ``subprocess`` + ``shell=True`` categorically; this call is not exploitable
    for the reasons above.)
    """
    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=_SECRET_COMMAND_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise SecretNotFoundError(f"{label} timed out after {_SECRET_COMMAND_TIMEOUT:g}s") from None
    except OSError as exc:
        raise SecretNotFoundError(f"{label} could not run ({type(exc).__name__})") from None
    if proc.returncode != 0:
        raise SecretNotFoundError(f"{label} failed (exit {proc.returncode})")
    secret = proc.stdout.strip()
    if not secret:
        raise SecretNotFoundError(f"{label} printed nothing")
    return secret


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    """XDG-compliant default config path: ``$XDG_CONFIG_HOME/centaur/config.toml``.

    An absolute ``$XDG_CONFIG_HOME`` wins; otherwise the spec's fallback of ``~/.config`` is used.
    """
    source = os.environ if env is None else env
    base = source.get("XDG_CONFIG_HOME", "")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".config"
    return root / "centaur" / "config.toml"


def default_state_dir(env: Mapping[str, str] | None = None) -> Path:
    """XDG-compliant default for the state dir: ``$XDG_STATE_HOME/centaur`` (``~/.local/state``).

    Mirrors :func:`default_config_path`: an absolute ``$XDG_STATE_HOME`` wins, otherwise the spec's
    fallback of ``~/.local/state`` is used.
    """
    source = os.environ if env is None else env
    base = source.get("XDG_STATE_HOME", "")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".local" / "state"
    return root / "centaur"


def load_settings(path: Path | None = None, *, env: Mapping[str, str] | None = None) -> Settings:
    """Load and validate the config at ``path`` (default: :func:`default_config_path`).

    The file is required: a missing one raises :class:`MissingConfigError` naming the resolved path
    and ``centaur configure``. Every other load failure (unreadable or malformed TOML, a bad
    ``schema_version``, a schema violation, a model id that does not fit the backend) raises a
    :class:`ConfigError` carrying the same configure hint.
    """
    resolved = path or default_config_path(env)
    try:
        with resolved.open("rb") as handle:
            document = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise MissingConfigError(f"no centaur config at {resolved}; {CONFIGURE_HINT}") from exc
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise _with_hint(f"failed to read configuration file {resolved}: {exc}") from exc

    version = document.get("schema_version", SCHEMA_VERSION)
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        raise _with_hint(
            f"unsupported centaur schema_version {version!r} in {resolved}; "
            f"expected {SCHEMA_VERSION}"
        )

    # The document is flat and centaur-specific: tables map straight onto ServerSettings, no
    # server/globals split and no deep-merge. ``schema_version`` is consumed above, not a field.
    fields = {key: value for key, value in document.items() if key != "schema_version"}
    try:
        server = ServerSettings.model_validate(fields)
    except ValidationError as exc:
        raise _with_hint(f"invalid configuration in {resolved}: {exc}") from exc
    settings = Settings(path=resolved, server=server)
    try:
        settings.validate_models()
    except ConfigError as exc:
        raise _with_hint(f"invalid configuration in {resolved}: {exc}") from exc
    return settings


def _with_hint(message: str) -> ConfigError:
    """A :class:`ConfigError` for ``message`` with the ``centaur configure`` hint appended."""
    return ConfigError(f"{message}\n({CONFIGURE_HINT} to regenerate it)")
