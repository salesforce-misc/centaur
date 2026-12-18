"""The ``centaur_reflect`` flow: reflect on one ``(task_id, repo)`` episode in ``toollog.db``.

Parent-side and READ-ONLY: it never takes the session lock, and never touches a tree, manifest,
plan or git state. The episode (:func:`load_episode`) is the task's ``toollog`` rows (tool
calls) for the repo, their ``turnlog`` rows (agent turns, joined by ``tool_uuid``), and which of
those turns still have ``messagelog`` rows. Two passes:

* **Deterministic** (always; the whole of ``fast=True``): pure functions over the episode —
  :func:`economics` (per stage / per model / totals from the turnlog token columns),
  :func:`lineage` (calls per tool from toollog, inner-loop maxima, skipped warmups, soft limits,
  warnings, errored turns and calls, and the nono ``session_diagnostics()`` denials/diagnostics
  saved on each turn), and :func:`pr_outcome` (the latest ok land call's PR from its ``result``,
  via an injectable :class:`GhClient` over the host's ``gh``). No model, no sandbox.
* **Judge** (``fast=False``): each selected model turn (one with messagelog rows) is replayed, as a
  compact parent-rendered transcript of its messagelog ``parts``, to a tool-less judge in its own
  tightly sandboxed turn (``centaur.agents.reflect.child``, ``plan`` profile, no roots, no tools).
  Which turns are judged is picked by ``tool`` through the named :data:`ADAPTERS`
  registry; a turn of a tool with no adapter is reported ``no_adapter``, a failed judge turn
  ``judge_error``. A turn whose messages were swept by retention is simply not selected.

The reflect call is its own ``centaur_reflect`` toollog row (written by the tool's scope) and each
judge turn a turnlog row under it; recording is best-effort and never fails the tool. Reflect's own
calls are excluded from the episode it reads.
"""

from __future__ import annotations

import asyncio
import functools
import json
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from centaur import state, toollog, workspace
from centaur.agents.reflect.types import (
    Economics,
    ErrorTurn,
    FollowupCommit,
    JudgeFinding,
    JudgeResult,
    Lineage,
    PrOutcome,
    ReflectReport,
    SandboxDenial,
    SandboxDenials,
    SandboxDiagnostic,
    SkippedJudgment,
    SkippedStage,
    StageEconomics,
)
from centaur.config import IdentityProfile, ModelTurn, Settings
from centaur.sandbox import AgentTurn, AgentTurnRunner
from centaur.sandbox.host import host_profile

_REFLECT_TOOL = "centaur_reflect"
_JUDGE_CHILD = "centaur.agents.reflect.child"
_DENIAL_KEYS = ("denials", "ipc_denials", "violations")
_MAX_DENIAL_ENTRIES = 50
_MAX_DIFF_CHARS = 20_000
_MAX_PART_CHARS = 1_000
# Follow-up commits more than this far apart start a new push cycle (best-effort burst grouping).
_PUSH_CYCLE_GAP_S = 600.0


@dataclass
class ReflectInputs:
    task_id: str
    target_repo: str
    fast: bool = False


class GhClient(Protocol):
    """The ``gh`` reads reflect needs (injectable so tests never reach GitHub)."""

    def pr_view(self, url: str) -> dict[str, Any]: ...

    def revert_search(self, repo: str, number: int) -> list[dict[str, Any]]: ...

    def pr_diff(self, url: str) -> str: ...


class HostGh:
    """The default :class:`GhClient`: the host's ``gh`` auth, run in the unsandboxed parent.

    Each call runs as the identity profile matching the PR URL's host and owner
    (:func:`workspace.pr_url_identity`); ``revert_search`` reuses the identity of the PR last
    viewed in that ``owner/repo``. All commands target the URL's host explicitly.
    """

    def __init__(self, identities: Mapping[str, IdentityProfile] | None = None) -> None:
        self._identities: Mapping[str, IdentityProfile] = identities or {}
        self._destinations: dict[str, tuple[str, workspace.Identity | None]] = {}

    def _destination(self, url: str) -> tuple[str, workspace.Identity | None]:
        host = workspace.pr_url_host(url)
        identity = workspace.pr_url_identity(self._identities, url)
        repo, _ = _repo_and_number(url, {})
        self._destinations[repo.lower()] = host, identity
        return host, identity

    def pr_view(self, url: str) -> dict[str, Any]:
        fields = "state,mergedAt,createdAt,commits,headRefOid,title,number"
        host, identity = self._destination(url)
        raw = workspace._gh("pr", "view", url, "--json", fields, identity=identity, host=host)
        return dict(json.loads(raw))

    def revert_search(self, repo: str, number: int) -> list[dict[str, Any]]:
        # Only MERGED revert PRs count: a merely-opened revert PR hasn't undone anything. gh treats
        # --search as overriding --state, so the merged filter goes in the query (is:merged), not a
        # --state pair.
        host, identity = self._destinations[repo.lower()]
        raw = workspace._gh(
            "pr",
            "list",
            "--repo",
            f"{host}/{repo}",
            "--search",
            f"Revert in:title #{number} is:merged",
            "--json",
            "number,title",
            identity=identity,
            host=host,
        )
        return list(json.loads(raw or "[]"))

    def pr_diff(self, url: str) -> str:
        host, identity = self._destination(url)
        return workspace._gh("pr", "diff", url, identity=identity, host=host)


@dataclass
class ReflectDeps:
    settings: Settings
    runner: AgentTurnRunner | None = None
    gh: GhClient | None = None


# --- adapter registry -----------------------------------------------------------------------------


def _any_turn(_row: Mapping[str, Any]) -> bool:
    return True


@dataclass(frozen=True)
class JudgeAdapter:
    """How to judge one family of tools' turns.

    ``tools`` names the tools it covers, ``episode_attrs`` the attributes that scope its episode,
    ``rubric`` the judge's extra instructions, and ``select(turn)`` which of its turns (among those
    with messagelog rows) get judged.
    """

    name: str
    tools: frozenset[str]
    episode_attrs: tuple[str, ...]
    rubric: str
    select: Callable[[Mapping[str, Any]], bool]


FACTORY_ADAPTER = JudgeAdapter(
    name="factory",
    tools=frozenset({"centaur_plan", "centaur_implement", "centaur_verify", "centaur_land"}),
    episode_attrs=("task_id", "repo_key"),
    rubric=(
        "This is a turn of the centaur software factory (plan -> implement -> verify -> land) for "
        "one task in one repo. Judge whether the turn used its budget well toward the plan."
    ),
    # Land runs no model, so it has no turns: it only contributes mismatch context.
    select=_any_turn,
)

ADAPTERS: dict[str, JudgeAdapter] = {tool: FACTORY_ADAPTER for tool in FACTORY_ADAPTER.tools}


def adapter_for(tool: str) -> JudgeAdapter | None:
    """The adapter that judges ``tool``'s turns, or ``None`` (recorded as ``no_adapter``)."""
    return ADAPTERS.get(tool)


# --- deterministic pass ---------------------------------------------------------------------------


def _attrs(row: Mapping[str, Any]) -> dict[str, Any]:
    attrs = row.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _row_repo_key(row: Mapping[str, Any]) -> str | None:
    attrs = _attrs(row)
    key = attrs.get("repo_key")
    if key:
        return str(key)
    target = attrs.get("target_repo")
    return workspace.repo_name(str(target)) if target else None


@dataclass
class Episode:
    """One ``(task_id, repo)`` episode: its tool calls, their turns, which have messages.

    ``tools`` are toollog rows and ``turns`` turnlog rows (with ``tool`` joined in), oldest first;
    ``with_messages`` is the set of turn uuids that still have messagelog rows.
    """

    tools: list[dict[str, Any]] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)
    with_messages: set[str] = field(default_factory=set)


def load_episode(
    db_path: Path,
    task_id: str,
    repo_key: str,
    *,
    retention_days: int = toollog.DEFAULT_MESSAGE_RETENTION_DAYS,
) -> Episode:
    """The episode's tool calls (oldest first, excluding reflect's own) and their turns.

    Selects calls by the indexed toollog ``manifest_id`` column (== the task id), then drops
    reflect's own rows and filters on the repo in Python — ``repo_key``, else
    ``repo_name(target_repo)`` — so rows without ``repo_key`` still group correctly.

    ``retention_days`` is forwarded to every :mod:`toollog` read so the messagelog sweep each
    ``open_db`` runs honours the configured retention — reflect may be the first open in a
    fresh MCP server process, and a default retention would otherwise sweep the very
    transcripts it is about to judge.
    """
    rows = toollog.tool_rows_for_manifest(db_path, task_id, retention_days=retention_days)
    tools = [
        row for row in rows if row.get("tool") != _REFLECT_TOOL and _row_repo_key(row) == repo_key
    ]
    uuids = [str(row["tool_uuid"]) for row in tools]
    return Episode(
        tools=tools,
        turns=toollog.turns_for(db_path, uuids, retention_days=retention_days),
        with_messages=toollog.turns_with_messages(db_path, uuids, retention_days=retention_days),
    )


def _stage(row: Mapping[str, Any]) -> str:
    attrs = _attrs(row)
    if attrs.get("stage"):
        return str(attrs["stage"])
    mode, agent = attrs.get("mode"), attrs.get("agent")
    if mode and agent:
        return f"{mode}/{agent}"
    return str(mode or agent or "")


def _num(value: Any) -> float:
    return float(value) if isinstance(value, int | float) else 0.0


def _sum(rows: Sequence[Mapping[str, Any]], **identity: str | None) -> StageEconomics:
    return StageEconomics(
        **identity,
        turns=len(rows),
        requests=int(sum(_num(r.get("requests")) for r in rows)),
        tool_calls=int(sum(_num(r.get("tool_calls")) for r in rows)),
        total_tokens=int(sum(_num(r.get("total_tokens")) for r in rows)),
        input_tokens=int(sum(_num(r.get("input_tokens")) for r in rows)),
        output_tokens=int(sum(_num(r.get("output_tokens")) for r in rows)),
        cache_read_tokens=int(sum(_num(r.get("cache_read_tokens")) for r in rows)),
        cache_write_tokens=int(sum(_num(r.get("cache_write_tokens")) for r in rows)),
        reasoning_tokens=int(sum(_num(r.get("reasoning_tokens")) for r in rows)),
        duration_ms=int(sum(_num(r.get("duration_ms")) for r in rows)),
    )


def economics(rows: Sequence[Mapping[str, Any]]) -> Economics:
    """Sum the turnlog metric columns per ``(tool, stage)``, per ``model``, and overall."""
    by_stage: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    by_model: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_stage.setdefault((str(row.get("tool") or ""), _stage(row)), []).append(row)
        model_id = row.get("model") or _attrs(row).get("model_id")
        if model_id:
            by_model.setdefault(str(model_id), []).append(row)
    return Economics(
        per_stage=[
            _sum(group, tool=tool, stage=stage) for (tool, stage), group in by_stage.items()
        ],
        per_model=[_sum(group, model_id=model_id) for model_id, group in by_model.items()],
        totals=_sum(rows),
    )


def _max_int(rows: Sequence[Mapping[str, Any]], key: str) -> int | None:
    values = [v for r in rows if isinstance(v := _attrs(r).get(key), int)]
    return max(values) if values else None


def _sandbox_facts(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[SandboxDenials, list[SandboxDiagnostic]]:
    """Denials + diagnostics from each row's saved nono ``session_diagnostics()`` dict.

    Tolerant by design: a missing/non-dict ``diagnostics`` or a non-list value under any key is
    simply absent.
    """
    count = 0
    entries: list[SandboxDenial] = []
    diags: list[SandboxDiagnostic] = []
    for row in rows:
        saved = _attrs(row).get("diagnostics")
        if not isinstance(saved, dict):
            continue
        turn_uuid = str(row.get("turn_uuid", ""))
        for key in _DENIAL_KEYS:
            values = saved.get(key)
            if not isinstance(values, list):
                continue
            count += len(values)
            for value in values:
                if len(entries) < _MAX_DENIAL_ENTRIES:
                    entries.append(SandboxDenial(source=key, turn_uuid=turn_uuid, entry=value))
        hints = saved.get("diagnostics")
        if isinstance(hints, list):
            for hint in hints:
                if not isinstance(hint, dict):
                    continue
                diags.append(
                    SandboxDiagnostic(
                        turn_uuid=turn_uuid,
                        code=_opt_str(hint.get("code")),
                        severity=_opt_str(hint.get("severity")),
                        message=_opt_str(hint.get("message")),
                        path=_opt_str(hint.get("path")),
                    )
                )
    return SandboxDenials(count=count, entries=entries), diags


def _opt_str(value: Any) -> str | None:
    return None if value is None else str(value)


def lineage(episode: Episode) -> Lineage:
    """What happened in the episode: calls per tool (toollog) plus the turns' saved attributes."""
    invocations: dict[str, int] = {}
    skipped: list[SkippedStage] = []
    warnings: list[str] = []
    errors: list[ErrorTurn] = []
    soft_hits = 0
    for call in episode.tools:
        tool = str(call.get("tool") or "")
        invocations[tool] = invocations.get(tool, 0) + 1
        if call.get("status") == "error":
            errors.append(
                ErrorTurn(
                    tool_uuid=_opt_str(call.get("tool_uuid")),
                    tool=tool,
                    stage=_opt_str(_attrs(call).get("mode")),
                    error=_opt_str(_attrs(call).get("error")),
                )
            )
    turns = episode.turns
    for row in turns:
        tool = str(row.get("tool") or "")
        attrs = _attrs(row)
        uuid = str(row.get("turn_uuid", ""))
        if attrs.get("warmup_skipped"):
            skipped.append(
                SkippedStage(
                    turn_uuid=uuid,
                    tool=tool,
                    stage="warmup",
                    reason=_opt_str(attrs.get("skip_reason")),
                )
            )
        if row.get("status") == "error":
            errors.append(
                ErrorTurn(
                    turn_uuid=uuid,
                    tool_uuid=_opt_str(row.get("tool_uuid")),
                    tool=tool,
                    stage=_stage(row) or None,
                    error=_opt_str(attrs.get("error")),
                )
            )
        if attrs.get("soft_limit_hit"):
            soft_hits += 1
        row_warnings = attrs.get("warnings")
        if isinstance(row_warnings, list):
            warnings.extend(str(w) for w in row_warnings if str(w) not in warnings)
    denials, diags = _sandbox_facts(turns)
    return Lineage(
        invocations=invocations,
        max_review_loop=_max_int(
            [r for r in turns if r.get("tool") == "centaur_implement"], "review_loop"
        ),
        max_review_iteration=_max_int(
            [r for r in turns if r.get("tool") == "centaur_plan"], "review_iteration"
        ),
        skipped=skipped,
        soft_limit_hits=soft_hits,
        warnings=warnings,
        sandbox_denials=denials,
        sandbox_diagnostics=diags,
        error_turns=errors,
    )


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _repo_and_number(url: str, data: Mapping[str, Any]) -> tuple[str, int | None]:
    """``owner/repo`` and the PR number from a ``https://host/owner/repo/pull/N`` url."""
    parts = [p for p in url.split("/") if p]
    repo = ""
    number: int | None = None
    if "pull" in parts:
        i = parts.index("pull")
        if i >= 2:
            repo = f"{parts[i - 2]}/{parts[i - 1]}"
        if i + 1 < len(parts) and parts[i + 1].isdigit():
            number = int(parts[i + 1])
    if isinstance(data.get("number"), int):
        number = int(data["number"])
    return repo, number


def _followups(commits: Sequence[Any], pushed_sha: str) -> tuple[list[FollowupCommit], int | None]:
    """Follow-up commits (those after ``pushed_sha``) + best-effort push cycles.

    A commit is a follow-up iff its position is after ``pushed_sha``. A ``pushed_sha`` absent from
    the list makes every commit "after" it.
    """
    shas = [str(c.get("oid", "")) if isinstance(c, dict) else "" for c in commits]
    pushed_at = shas.index(pushed_sha) if pushed_sha and pushed_sha in shas else -1
    found: list[FollowupCommit] = []
    dates: list[datetime | None] = []
    seen: set[str] = set()
    for i, commit in enumerate(commits):
        if not isinstance(commit, dict) or not shas[i] or shas[i] in seen:
            continue
        if i <= pushed_at:
            continue
        authors = commit.get("authors")
        emails = [
            str(a.get("email") or "")
            for a in (authors if isinstance(authors, list) else [])
            if isinstance(a, dict)
        ]
        seen.add(shas[i])
        found.append(
            FollowupCommit(
                sha=shas[i],
                author_email=emails[0] if emails else None,
                reason="after_pushed_sha",
            )
        )
        dates.append(_parse_ts(commit.get("committedDate")))
    cycles: int | None = None
    if found and all(d is not None for d in dates):
        ordered = sorted(d for d in dates if d is not None)
        cycles = 1 + sum(
            1
            for prev, cur in zip(ordered, ordered[1:], strict=False)
            if (cur - prev).total_seconds() > _PUSH_CYCLE_GAP_S
        )
    elif not found:
        cycles = 0
    return found, cycles


def _land_field(land_row: Mapping[str, Any], key: str) -> str:
    """A land call's ``key`` from its ``result``, falling back to its ``attributes``."""
    result = land_row.get("result")
    value = result.get(key) if isinstance(result, dict) else None
    return str(value or _attrs(land_row).get(key) or "")


def pr_outcome(land_row: Mapping[str, Any], gh: GhClient) -> PrOutcome:
    """The PR outcome for a land call, from ``gh pr view`` (no review fetch). Never raises.

    A ``gh`` failure is surfaced as ``error``; the revert check is a best-effort title search whose
    own failure leaves ``reverted`` unknown (``None``).
    """
    url = _land_field(land_row, "pull_request_url")
    try:
        data = gh.pr_view(url)
    except Exception as exc:  # noqa: BLE001 - a gh failure never fails the tool
        return PrOutcome(url=url, error=f"{type(exc).__name__}: {exc}")
    state = _opt_str(data.get("state"))
    merged_at = _opt_str(data.get("mergedAt"))
    merged = state == "MERGED" or bool(merged_at)
    created, merged_ts = _parse_ts(data.get("createdAt")), _parse_ts(merged_at)
    time_to_merge = (
        (merged_ts - created).total_seconds() if created is not None and merged_ts else None
    )
    reverted: bool | None = None
    repo, number = _repo_and_number(url, data)
    if repo and number is not None:
        try:
            hits = gh.revert_search(repo, number)
            reverted = any(
                "revert" in str(h.get("title", "")).lower() and f"#{number}" in str(h.get("title"))
                for h in hits
                if isinstance(h, dict)
            )
        except Exception:  # noqa: BLE001 - revert detection is best-effort (tri-state)
            reverted = None
    commits = data.get("commits")
    followups, cycles = _followups(
        commits if isinstance(commits, list) else [], _land_field(land_row, "pushed_sha")
    )
    return PrOutcome(
        url=url,
        state=state,
        merged=merged,
        merged_at=merged_at,
        reverted=reverted,
        time_to_merge_s=time_to_merge,
        human_followup=bool(followups),
        followup_commit_count=len(followups),
        followup_commits=followups,
        followup_push_cycles=cycles,
    )


def _latest_land(tools: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The latest ok ``centaur_land`` call that opened (or found) a PR."""
    lands = [
        r
        for r in tools
        if r.get("tool") == "centaur_land"
        and r.get("status") == "ok"
        and _land_field(r, "pull_request_url")
    ]
    return lands[-1] if lands else None


# --- transcript -----------------------------------------------------------------------------------


def _clip(text: str, limit: int = _MAX_PART_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + " …"


def _part_line(part: Mapping[str, Any]) -> str | None:
    kind = part.get("part_kind")
    if kind == "user-prompt":
        content = part.get("content")
        return f"user: {_clip(content if isinstance(content, str) else json.dumps(content))}"
    if kind == "text":
        return f"assistant: {_clip(str(part.get('content', '')))}"
    if kind == "tool-call":
        args = part.get("args")
        args_text = args if isinstance(args, str) else json.dumps(args, default=str)
        return f"call {part.get('tool_name', '?')}({_clip(args_text, 300)})"
    if kind == "tool-return":
        content = part.get("content")
        text = content if isinstance(content, str) else json.dumps(content, default=str)
        return f"return {part.get('tool_name', '?')}: {_clip(text, 500)}"
    if kind == "retry-prompt":
        content = part.get("content")
        text = content if isinstance(content, str) else json.dumps(content, default=str)
        return f"retry {part.get('tool_name') or ''}: {_clip(text, 300)}".replace("  ", " ")
    return None  # system prompts / thinking: noise for the judge


def render_transcript(messages: Sequence[Any], max_tokens: int) -> str:
    """Compact pydantic-ai message JSON into role / tool-call / tool-return lines.

    Parent-side and pure. Bounded at ~``max_tokens`` (4 chars per token); past the cap the text is
    cut and a truncation marker appended. Unknown shapes are skipped, never fatal.
    """
    lines: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        parts = message.get("parts")
        for part in parts if isinstance(parts, list) else []:
            if isinstance(part, dict) and (line := _part_line(part)) is not None:
                lines.append(line)
    text = "\n".join(lines)
    limit = max(0, max_tokens) * 4
    if len(text) <= limit:
        return text
    marker = f"\n[... transcript truncated at ~{max_tokens} tokens ...]"
    return text[: max(0, limit - len(marker))] + marker


# --- judge pass -----------------------------------------------------------------------------------


def _mismatch_context(
    settings: Settings,
    inputs: ReflectInputs,
    land: Mapping[str, Any] | None,
    gh: GhClient,
) -> str:
    """Best-effort plan + PR-diff context so the judge can flag a mismatch; empty when none."""
    sections: list[str] = []
    try:
        stored = state.get_plan(settings.state_db, inputs.task_id)
        if stored is not None:
            sections.append(f"PLAN:\n{stored.content.model_dump_json(indent=1)}")
    except Exception:  # noqa: BLE001 - mismatch context is best-effort
        pass
    url = _land_field(land, "pull_request_url") if land is not None else ""
    if url:
        try:
            diff = gh.pr_diff(url)
            if len(diff) > _MAX_DIFF_CHARS:
                diff = diff[:_MAX_DIFF_CHARS] + "\n[... diff truncated ...]"
            sections.append(f"PR DIFF:\n{diff}")
        except Exception:  # noqa: BLE001 - mismatch context is best-effort
            pass
    return "\n\n".join(sections)


async def _judge_turn(
    deps: ReflectDeps,
    runner: AgentTurnRunner,
    inputs: ReflectInputs,
    repo_key: str,
    row: Mapping[str, Any],
    adapter: JudgeAdapter,
    mismatch_context: str,
    mt: ModelTurn,
) -> JudgeResult:
    """Judge ``row``'s messagelog transcript in one sandboxed turn; record it; raise on failure.

    ``mt`` is the judge's parent-resolved model descriptor + endpoint/key
    (:meth:`Settings.model_turn`); the child builds the model from it.
    """
    settings = deps.settings
    cfg = settings.reflect
    # The judge's fully-resolved config, through the same shared path as every agent: every budget
    # field reaches the turn (RLIMIT_FSIZE, retries, warnings, soft limit, loop detection).
    model_id = settings.resolved_model_config("reflect.judge").model
    budget = settings.turn_budget("reflect.judge", mt)
    reasoning_effort = mt.descriptor["thinking"]
    obs = settings.observability
    messages = await asyncio.to_thread(
        toollog.messages_for,
        settings.toollog_db,
        str(row.get("turn_uuid", "")),
        retention_days=settings.toollog.message_retention_days,
    )
    turn = AgentTurn(
        module=_JUDGE_CHILD,
        model_base_url=mt.base_url,
        model_api_key=mt.api_key,
        otlp_endpoint=settings.phoenix_endpoint if obs.enabled else None,
        otlp_port=obs.port if obs.enabled else None,
        otlp_project=obs.project_name,
        **budget.turn_kwargs,
    )
    payload: dict[str, Any] = {
        "task_id": inputs.task_id,
        "turn_uuid": row.get("turn_uuid"),
        "tool": row.get("tool"),
        "stage": _stage(row),
        "sandbox_protocol": runner.policy.describe(derived_hosts=settings.model_hosts),
        "rubric": adapter.rubric,
        "mismatch_context": mismatch_context,
        "transcript": render_transcript(messages, cfg.max_transcript_tokens),
        "model": budget.model_block,
    }
    scratch_root = settings.state_dir / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="centaur-reflect-", dir=scratch_root))
    timer = toollog.TurnTimer()
    try:
        result = await asyncio.to_thread(runner.run, turn, payload, scratch=scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    ok = result.ok and result.result is not None
    metrics = result.metrics or {}
    _record(
        settings,
        status="ok" if ok else "error",
        timer=timer,
        model=model_id,
        metrics=metrics,
        sandbox=toollog.sandbox_attributes(
            runner.policy, derived_hosts=settings.model_hosts, host=host_profile()
        ),
        attributes={
            "stage": "judge",
            "task_id": inputs.task_id,
            "target_repo": inputs.target_repo or None,
            "repo_key": repo_key,
            "judged_turn_uuid": row.get("turn_uuid"),
            "judged_tool": row.get("tool"),
            "adapter": adapter.name,
            "model_id": model_id,
            "reasoning_effort": reasoning_effort,
            "exit_code": result.exit_code,
            "diagnostics": result.diagnostics,
        },
    )
    if not ok:
        detail = result.stderr.strip() or f"exit code {result.exit_code}"
        raise RuntimeError(f"judge turn failed: {detail}")
    data = dict(result.result or {})
    data.pop("_trace_id", None)
    return JudgeResult.model_validate(data)


async def _judge_pass(
    deps: ReflectDeps,
    inputs: ReflectInputs,
    repo_key: str,
    episode: Episode,
    gh: GhClient,
) -> tuple[list[JudgeFinding], list[str], list[str], list[SkippedJudgment]]:
    """Judge each selected model turn (up to ``max_judged_turns``); failures become skips.

    Only turns with messagelog rows are candidates: a turn with no (or swept) messages has no
    transcript to judge.
    """
    settings = deps.settings
    cfg = settings.reflect
    skipped: list[SkippedJudgment] = []
    selected: list[tuple[Mapping[str, Any], JudgeAdapter]] = []
    for turn in episode.turns:
        uuid, tool = str(turn.get("turn_uuid", "")), str(turn.get("tool") or "")
        if uuid not in episode.with_messages:
            continue
        adapter = adapter_for(tool)
        if adapter is None:
            skipped.append(SkippedJudgment(turn_uuid=uuid, tool=tool, reason="no_adapter"))
            continue
        if not adapter.select(turn):
            continue
        if len(selected) >= cfg.max_judged_turns:
            skipped.append(SkippedJudgment(turn_uuid=uuid, tool=tool, reason="cap"))
            continue
        selected.append((turn, adapter))

    findings: list[JudgeFinding] = []
    mismatches: list[str] = []
    judged: list[str] = []
    if not selected:
        return findings, mismatches, judged, skipped
    runner = deps.runner
    owned = False
    try:
        if runner is None:
            # Tightest profile, model-provider egress only (the judge has no tools).
            runner = AgentTurnRunner(*settings.model_hosts, policy=settings.sandbox.resolve("plan"))
            owned = True
        mt = settings.model_turn("reflect.judge")
    except Exception as exc:  # noqa: BLE001 - no judge is possible; the deterministic report stands
        if owned and runner is not None:
            runner.close()
        for row, _adapter in selected:
            skipped.append(
                SkippedJudgment(
                    turn_uuid=str(row.get("turn_uuid", "")),
                    tool=str(row.get("tool", "")),
                    reason="judge_error",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
        return findings, mismatches, judged, skipped
    try:
        await _judge_rows(
            deps,
            runner,
            inputs,
            repo_key,
            episode.tools,
            selected,
            gh,
            mt,
            findings,
            mismatches,
            judged,
            skipped,
        )
    finally:
        if owned:
            runner.close()
    return findings, mismatches, judged, skipped


async def _judge_rows(
    deps: ReflectDeps,
    runner: AgentTurnRunner,
    inputs: ReflectInputs,
    repo_key: str,
    tools: Sequence[Mapping[str, Any]],
    selected: Sequence[tuple[Mapping[str, Any], JudgeAdapter]],
    gh: GhClient,
    mt: ModelTurn,
    findings: list[JudgeFinding],
    mismatches: list[str],
    judged: list[str],
    skipped: list[SkippedJudgment],
) -> None:
    """Judge each selected row in turn, appending into the caller's accumulators."""
    context = await asyncio.to_thread(
        _mismatch_context, deps.settings, inputs, _latest_land(tools), gh
    )
    for row, adapter in selected:
        uuid, tool = str(row.get("turn_uuid", "")), str(row.get("tool") or "")
        try:
            verdict = await _judge_turn(deps, runner, inputs, repo_key, row, adapter, context, mt)
        except Exception as exc:  # noqa: BLE001 - a failed judge turn is a skip, not a failure
            skipped.append(
                SkippedJudgment(turn_uuid=uuid, tool=tool, reason="judge_error", detail=str(exc))
            )
            continue
        judged.append(uuid)
        # Pin each finding to the row actually judged, not the model's echo of it.
        findings.extend(
            f.model_copy(update={"turn_uuid": uuid, "tool": tool, "stage": _stage(row)})
            for f in verdict.findings
        )
        if verdict.mismatch:
            mismatches.append(f"{uuid}: {verdict.mismatch}")


# --- recording + entry point ----------------------------------------------------------------------


def _record(
    settings: Settings,
    *,
    status: str,
    timer: toollog.TurnTimer,
    attributes: dict[str, Any],
    model: str,
    metrics: Mapping[str, Any] | None = None,
    sandbox: dict[str, Any] | None = None,
) -> None:
    """Record one judge turn under the reflect call's ``tool_uuid``. Never raises (best-effort).

    ``model`` is the judge's resolved [reflect] model.
    """
    toollog.record_turn_safe(
        settings.toollog_db,
        status=status,
        model=model,
        metrics=metrics,
        duration_ms=timer.elapsed_ms(),
        sandbox=sandbox,
        attributes=attributes,
        retention_days=settings.toollog.message_retention_days,
    )


async def run_reflect(inputs: ReflectInputs, deps: ReflectDeps) -> ReflectReport:
    """Reflect on one ``(task_id, repo)`` episode: the deterministic pass, then the judge."""
    settings = deps.settings
    repo_key = workspace.repo_name(inputs.target_repo)
    gh: GhClient = deps.gh if deps.gh is not None else HostGh(settings.identities)
    episode = await asyncio.to_thread(
        functools.partial(
            load_episode,
            settings.toollog_db,
            inputs.task_id,
            repo_key,
            retention_days=settings.toollog.message_retention_days,
        )
    )

    warnings: list[str] = []
    if not episode.tools:
        warnings.append(f"no toollog rows found for {inputs.task_id} in {repo_key}")
    land = _latest_land(episode.tools)
    outcome: PrOutcome | None = None
    if land is None:
        warnings.append("no successful centaur_land call in the episode; PR outcome unavailable")
    else:
        outcome = await asyncio.to_thread(pr_outcome, land, gh)

    findings: list[JudgeFinding] = []
    mismatches: list[str] = []
    judged: list[str] = []
    skipped: list[SkippedJudgment] = []
    if not inputs.fast:
        if settings.toollog.message_retention_days == 0:
            warnings.append(
                "no message transcripts are kept ([toollog] message_retention_days = 0), so no "
                "turn can be judged; set [toollog] message_retention_days above 0 to judge turns"
            )
        findings, mismatches, judged, skipped = await _judge_pass(
            deps, inputs, repo_key, episode, gh
        )

    _annotate_call(
        {
            "repo_key": repo_key,
            "episode_rows": len(episode.tools),
            "episode_turns": len(episode.turns),
            "judged_turns": len(judged) or None,
            "gh_error": outcome.error if outcome is not None else None,
        }
    )
    return ReflectReport(
        task_id=inputs.task_id,
        repo_key=repo_key,
        fast=inputs.fast,
        episode_rows=len(episode.tools),
        episode_turns=len(episode.turns),
        centaur_versions=sorted(
            {str(_attrs(r).get("centaur_version") or "unknown") for r in episode.tools}
        ),
        economics=economics(episode.turns),
        lineage=lineage(episode),
        outcome=outcome,
        findings=findings,
        mismatches=mismatches,
        judged_turns=judged,
        skipped_judgments=skipped,
        warnings=warnings,
    )


def _annotate_call(attributes: Mapping[str, Any]) -> None:
    """Add ``attributes`` to the enclosing ``centaur_reflect`` tool call. Never raises."""
    try:
        call = toollog.current_tool_call()
        if call is not None:
            call.attributes.update({k: v for k, v in attributes.items() if v is not None})
    except Exception:  # noqa: BLE001 - telemetry is best-effort; never fail the tool over it
        pass
