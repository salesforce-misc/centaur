"""Typed models for ``centaur_reflect``: the judge's output and the episode report.

The judge (``agents/reflect/agent.py``) returns a :class:`JudgeResult`; the parent-side flow
(``workflows/reflect.py``) assembles everything into a :class:`ReflectReport`, which the tool
returns serialized. All models are frozen so a report is a value, not a mutable accumulator.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_FROZEN = ConfigDict(frozen=True, extra="ignore")


class JudgeFinding(BaseModel):
    """One judged inefficiency or failure, tagged with the lever that would fix it.

    ``context``: the agent lacked (or was flooded with) information. ``prompt``: the instructions
    steered it wrong. ``orchestration``: the graph/budgets/loop structure around the turn did.
    """

    model_config = _FROZEN

    lever: Literal["context", "prompt", "orchestration"]
    symptom: str
    evidence: str
    turn_uuid: str
    tool: str
    stage: str
    suggestion: str | None = None


class JudgeResult(BaseModel):
    """The judge's structured output for one turn."""

    model_config = _FROZEN

    findings: list[JudgeFinding] = Field(default_factory=list)
    # A note when what the turn did diverges from what the plan/PR says it should have done.
    mismatch: str | None = None


class StageEconomics(BaseModel):
    """Summed concrete metrics for one ``(tool, stage)`` or one ``model_id`` (or the totals)."""

    model_config = _FROZEN

    tool: str | None = None
    stage: str | None = None
    model_id: str | None = None
    turns: int = 0
    requests: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    duration_ms: int = 0


class Economics(BaseModel):
    model_config = _FROZEN

    per_stage: list[StageEconomics] = Field(default_factory=list)
    per_model: list[StageEconomics] = Field(default_factory=list)
    totals: StageEconomics = Field(default_factory=StageEconomics)


class SkippedStage(BaseModel):
    """A skipped stage (e.g. a warmup), pinned to the turn that ran in its place."""

    model_config = _FROZEN

    turn_uuid: str
    tool: str
    stage: str | None = None
    reason: str | None = None


class SandboxDenial(BaseModel):
    """One nono denial entry, tagged with the ``session_diagnostics()`` key it came from."""

    model_config = _FROZEN

    source: Literal["denials", "ipc_denials", "violations"]
    turn_uuid: str
    entry: Any = None


class SandboxDenials(BaseModel):
    model_config = _FROZEN

    # The full count; ``entries`` is capped.
    count: int = 0
    entries: list[SandboxDenial] = Field(default_factory=list)


class SandboxDiagnostic(BaseModel):
    """One nono ``diagnostics`` entry (e.g. ``command_failed_likely_sandbox``) on a turn."""

    model_config = _FROZEN

    turn_uuid: str
    code: str | None = None
    severity: str | None = None
    message: str | None = None
    path: str | None = None


class ErrorTurn(BaseModel):
    """An errored turn (``turn_uuid``) or an errored tool call (``tool_uuid`` only)."""

    model_config = _FROZEN

    turn_uuid: str | None = None
    tool_uuid: str | None = None
    tool: str
    stage: str | None = None
    error: str | None = None


class Lineage(BaseModel):
    """What happened in the episode: invocations, inner loops, skips, limits, sandbox, errors."""

    model_config = _FROZEN

    # Estimated outer tool invocations per tool (inferred from row shapes).
    invocations: dict[str, int] = Field(default_factory=dict)
    max_review_loop: int | None = None  # implement
    max_review_iteration: int | None = None  # plan
    skipped: list[SkippedStage] = Field(default_factory=list)
    soft_limit_hits: int = 0
    warnings: list[str] = Field(default_factory=list)
    sandbox_denials: SandboxDenials = Field(default_factory=SandboxDenials)
    sandbox_diagnostics: list[SandboxDiagnostic] = Field(default_factory=list)
    error_turns: list[ErrorTurn] = Field(default_factory=list)


class FollowupCommit(BaseModel):
    model_config = _FROZEN

    sha: str
    author_email: str | None = None
    reason: Literal["after_pushed_sha"]


class PrOutcome(BaseModel):
    """What became of the PR land opened (from ``gh pr view``; no review fetch)."""

    model_config = _FROZEN

    url: str
    state: str | None = None
    merged: bool | None = None
    merged_at: str | None = None
    # Tri-state: None means the revert search could not run.
    reverted: bool | None = None
    time_to_merge_s: float | None = None
    human_followup: bool = False
    followup_commit_count: int = 0
    followup_commits: list[FollowupCommit] = Field(default_factory=list)
    # Best-effort grouping of follow-up commits into bursts (None without commit dates).
    followup_push_cycles: int | None = None
    error: str | None = None


class SkippedJudgment(BaseModel):
    model_config = _FROZEN

    turn_uuid: str
    tool: str
    reason: Literal["no_adapter", "judge_error", "cap"]
    detail: str | None = None


class ReflectReport(BaseModel):
    """The reflection over one ``(task_id, repo_key)`` episode."""

    model_config = _FROZEN

    task_id: str
    repo_key: str
    fast: bool = False
    # toollog rows (tool calls) and turnlog rows (agent turns) in the episode.
    episode_rows: int = 0
    episode_turns: int = 0
    # Sorted distinct toollog ``centaur_version`` values; rows without one count as "unknown".
    centaur_versions: list[str] = Field(default_factory=list)
    economics: Economics = Field(default_factory=Economics)
    lineage: Lineage = Field(default_factory=Lineage)
    outcome: PrOutcome | None = None
    findings: list[JudgeFinding] = Field(default_factory=list)
    mismatches: list[str] = Field(default_factory=list)
    judged_turns: list[str] = Field(default_factory=list)
    skipped_judgments: list[SkippedJudgment] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
