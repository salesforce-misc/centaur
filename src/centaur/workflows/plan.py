"""The ``centaur_plan`` graph: draft, revise, or approve a plan — all fully local.

Human review happens *between* tool calls (follow-up mode), not inside one, so there is no
elicitation and the graph is a single terminating run per call. ``prepare`` resolves identity and
returns a mode discriminator; a decision node routes on it (topology is declared in one place in
:func:`build_plan_graph`)::

    prepare --(draft)--> draft -> review -> review_outcome ─┐ (approve|exhausted) -> finalize -> End
                            ^ (request_changes, < max) via planner revise │
                            └──────────────────────────────────────────────┘
    prepare --(revise)-> revise  -> End(needs_review)
    prepare --(approve)-> approve -> End(approved)

The whole flow is local: **no git, no clone, no PR**. A DRAFT runs an internal review loop: the
planner drafts, a dedicated reviewer (a cheaper model, same read-only grounding) checks the plan
against the code + requester context, answers open questions, and either approves (the plan is
auto-approved — implementation is still a separate, gated tool call) or sends it back to the planner
with its findings, up to ``max_review_iterations``. Planner and reviewer keep SEPARATE, PERSISTENT
message histories (carried on :class:`PlanState`, threaded into each sandboxed turn and back), so
each resumes where it left off across iterations; the two histories are never crossed. On exhaustion
the plan stays ``draft`` with unresolved findings recorded. ``max_review_iterations=0`` disables the
loop (a draft is a single planner turn).

The planner grounds on a read-only target checkout (plus any optional ``context_repos``, each a
shallow read-only clone mounted as an extra read root) and the parent stores the canonical typed
plan as a durable ``plan`` row in ``state.db`` (keyed by ``task_id``; see :mod:`centaur.state`).
There are NO plan files on disk — a draft/revise RETURNS the rendered markdown in its result so the
human reads the plan without a file. One set of grounding checkouts is created for the whole
draft+review loop and reused by every turn, so planner and reviewer ground on the identical commit.
User-facing revise reads the ``plan`` row, feeds the model its ``content`` and writes it back
symmetrically. Approve is a local state flip (``draft`` -> ``approved``) on the same
row as the content it approves (they physically cannot desync) that gates ``centaur_implement``.
``target_branch`` is resolved with ``git ls-remote`` (no clone).
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, cast

from pydantic_graph import Graph, GraphBuilder

from centaur import plans, state, toollog, workspace
from centaur.config import AgentName, ReasoningEffort, Settings
from centaur.requirements import Requirements, render_requirements_prompt
from centaur.sandbox import (
    AgentTurn,
    AgentTurnResult,
    AgentTurnRunner,
    SandboxError,
)
from centaur.sandbox.host import host_profile

_log = logging.getLogger(__name__)


class PlanCtx(Protocol):
    """The slice of the graph context the nodes and helpers actually use.

    Both pydantic-graph's ``StepContext`` (function steps) and ``GraphRunContext`` (class nodes)
    expose ``state`` and ``deps``, so typing against this Protocol decouples the helpers from the
    node authoring style and keeps them usable from the declarative ``@g.step`` functions below.
    """

    @property
    def state(self) -> PlanState: ...
    @property
    def deps(self) -> PlanDeps: ...


class PlanMode(StrEnum):
    """Which action a single ``centaur_plan`` call performs.

    ``REVIEW`` is not a user-facing mode: it is the sandboxed turn mode the draft's internal
    reviewer runs under (the child dispatches the reviewer agent on it).
    """

    DRAFT = "draft"
    REVISE = "revise"
    APPROVE = "approve"
    REVIEW = "review"


@dataclass
class PlanState:
    """Inputs plus everything the nodes build up during one call.

    Draft derives ``created``/``repo_key`` while generating the plan; follow-up modes recover the
    stored plan (``content``/``created``/``target_branch``) from the ``state.db`` ``plan`` row keyed
    by ``task_id``. The task id is the handle everywhere — there is no plan path (the canonical
    plan is a DB row, not a file).

    ``target_repo`` is owned by the manifest (passed in by the tool in every mode); it is needed
    here solely to ground the draft/revise planner turn against the right repo. ``requirements`` is
    the task's authoritative requirements row, loaded once by the tool and rendered into every
    planner and reviewer turn's payload (a parent-rendered snapshot; no DB handle crosses).

    ``target_branch`` is the branch the plan targets; when empty it defaults to the target repo's
    default branch (resolved authoritatively via ``git ls-remote``, with no clone).
    """

    mode: PlanMode
    context: str
    target_repo: str
    task_id: str
    target_branch: str = ""
    created: str = ""
    repo_key: str = ""
    requirements: Requirements | None = None
    # The Phoenix trace id of the last planner turn (empty when tracing is off). Surfaced for
    # correlating the run in observability.
    trace_id: str = ""
    # The target-repo commit SHA the planner grounded against this turn. Recorded in the plan's
    # front matter so an implementation agent can reason over drift between it and a later HEAD.
    plan_commit: str = ""
    # --- Draft review loop state ---
    # One read-only grounding checkout shared by every turn of the draft loop (planner + reviewer
    # ground on the identical commit). Created by _draft, removed by _finalize_draft.
    worktree: workspace.Worktree | None = None
    # The read-only context-repo checkouts ``(entry, checkout)`` mounted beside ``worktree`` for the
    # same loop (shared, created and removed with it). Empty when no context repo cloned.
    context_checkouts: tuple[tuple[str, workspace.Worktree], ...] = ()
    # The working plan content as the loop iterates (before it is finalized to disk).
    content: plans.PlanContent | None = None
    # SEPARATE, PERSISTENT serialized message histories, carried across loop iterations and threaded
    # into each sandboxed turn. The planner never sees the reviewer's history and vice-versa.
    planner_history: str = ""
    reviewer_history: str = ""
    # The reviewer's latest verdict and how many review iterations have run.
    review: plans.PlanReview | None = None
    review_iterations: int = 0
    # Reviewer findings still open when the loop exhausted (recorded into the final plan).
    unresolved_review: list[plans.PlanReviewFinding] = field(default_factory=list)


@dataclass
class PlanResult:
    mode: PlanMode
    status: str  # "needs_review" | "approved"
    task_id: str
    target_branch: str
    # The plan rendered as markdown (a VIEW of the canonical state.db row, never parsed back), so
    # the caller reads the plan without a file. Populated for every mode (draft/revise/approve).
    plan_markdown: str = ""
    # Phoenix trace id of the planner turn (empty for approve, or when tracing is off).
    trace_id: str = ""
    # Target-repo commit SHA the plan was grounded against (empty for approve).
    plan_commit: str = ""
    # Draft review-loop outcome, surfaced to the caller.
    review_iterations: int = 0
    review_verdict: str = ""
    unresolved_findings: int = 0


@dataclass
class PlanDeps:
    settings: Settings
    # Lazily created so an approve call (no model turn) never starts the sandbox proxy.
    runner: AgentTurnRunner | None = None


# -------------------------------------------------------------------------------------------------
# Node bodies, as plain async functions over :class:`PlanCtx`. The graph topology that wires them
# together lives in one place, in :func:`build_plan_graph`; these just do the work of one node.
# -------------------------------------------------------------------------------------------------


# Mode discriminators returned by ``prepare`` and matched by the graph's decision node. Carrying the
# branch as a typed value (not a returned node) is what lets the routing be declared in one place.
@dataclass(frozen=True)
class _ToDraft: ...


@dataclass(frozen=True)
class _ToRevise: ...


@dataclass(frozen=True)
class _ToApprove: ...


async def _prepare(ctx: PlanCtx) -> _ToDraft | _ToRevise | _ToApprove:
    """Resolve identity for the call — no cloning, no worktree, no git.

    Draft derives the repo_key + default branch (via ls-remote). Follow-up modes recover the stored
    plan (``created``/``target_branch``) from the ``state.db`` ``plan`` row. Returns the mode
    discriminator the decision node routes on.
    """
    if ctx.state.mode is not PlanMode.DRAFT:
        stored = _read_plan(ctx)
        ctx.state.created = stored.created
        ctx.state.target_branch = stored.target_branch
        ctx.state.repo_key = ctx.state.repo_key or workspace.repo_name(ctx.state.target_repo)
    else:
        ctx.state.created = ctx.state.created or plans.utc_timestamp()
        ctx.state.repo_key = workspace.repo_name(ctx.state.target_repo)
        # Default to the target repo's default branch when the caller named none. Resolved via
        # ls-remote (one network call, no clone) before any checkout exists.
        ctx.state.target_branch = ctx.state.target_branch or await asyncio.to_thread(
            _remote_default_branch, ctx.deps.settings, ctx.state.target_repo
        )
    if ctx.state.mode is PlanMode.APPROVE:
        return _ToApprove()
    if ctx.state.mode is PlanMode.REVISE:
        return _ToRevise()
    return _ToDraft()


# Decision markers for the review loop (matched by the review_outcome decision node).
@dataclass(frozen=True)
class _Approved: ...


@dataclass(frozen=True)
class _NeedsChanges: ...


@dataclass(frozen=True)
class _ToReview: ...


@dataclass(frozen=True)
class _SkipReview: ...


async def _draft(ctx: PlanCtx) -> _ToReview | _SkipReview:
    """First planner turn of a draft. Creates the shared grounding worktree; stores working content.

    Routes into the review loop when ``max_review_iterations > 0``, else straight to finalize (a
    single-turn draft). The plan row is written at
    :func:`_finalize_draft` once the loop ends, so a rejected iteration never writes a stale row.
    """
    await _ensure_worktree(ctx)
    content, ctx.state.planner_history = await _run_agent_turn(
        ctx,
        mode=PlanMode.DRAFT,
        profile=_planner_profile(ctx),
        output_model=plans.PlanContent,
        history=ctx.state.planner_history,
    )
    ctx.state.content = content
    if ctx.deps.settings.plan.max_review_iterations > 0:
        return _ToReview()
    return _SkipReview()


async def _review(ctx: PlanCtx) -> None:
    """Reviewer turn: judge the working plan against the code + context, over the shared worktree.

    Grounds identically to the planner (same read-only checkout) but runs the reviewer model with
    its own persistent history. Stores the :class:`PlanReview`; routing is in ``review_outcome``.
    """
    assert ctx.state.content is not None  # produced by _draft / _replan
    # Increment BEFORE the turn so the recorded review_iteration equals the COMPLETED count (1 for
    # the first review, 2 for the second); routing reads the value only after _review returns.
    ctx.state.review_iterations += 1
    review, ctx.state.reviewer_history = await _run_agent_turn(
        ctx,
        mode=PlanMode.REVIEW,
        profile=_reviewer_profile(ctx),
        output_model=plans.PlanReview,
        history=ctx.state.reviewer_history,
        current_plan=_plan_view(ctx, ctx.state.content),
    )
    ctx.state.review = review
    return None


async def _review_outcome(ctx: PlanCtx) -> _Approved | _NeedsChanges:
    """Route the review loop: approve/exhausted -> finalize; else (under the cap) -> replan.

    Proceed-soft on exhaustion: the remaining findings are recorded onto the state so
    :func:`_finalize_draft` can surface them in the plan — never dropped, never a hard fail.
    """
    review = ctx.state.review
    cfg = ctx.deps.settings.plan
    needs_changes = review is not None and not review.approved
    if needs_changes and ctx.state.review_iterations <= cfg.max_review_iterations:
        return _NeedsChanges()
    if review is not None and not review.approved:
        # Exhausted with findings standing: record them for the plan.
        ctx.state.unresolved_review = list(review.findings)
    return _Approved()


async def _replan(ctx: PlanCtx) -> None:
    """Planner revise-shaped turn seeded with the reviewer's feedback; reuses the planner's history.

    The planner picks up its own prior context and applies the reviewer's findings + answers. Stays
    on the shared worktree, so it re-grounds on the same commit. Loops back to ``_review``.
    """
    assert ctx.state.content is not None and ctx.state.review is not None
    content, ctx.state.planner_history = await _run_agent_turn(
        ctx,
        mode=PlanMode.REVISE,
        profile=_planner_profile(ctx),
        output_model=plans.PlanContent,
        history=ctx.state.planner_history,
        current_plan=_plan_view(ctx, ctx.state.content),
        context_override=_review_feedback_text(ctx.state.review),
        internal_replan=True,
    )
    ctx.state.content = content
    return None


async def _finalize_draft(ctx: PlanCtx) -> PlanResult:
    """Write the reviewed plan to the ``state.db`` plan row and tear down the worktree. Terminal.

    On reviewer approval the plan is auto-approved (``status=approved``) — consensus between planner
    and reviewer; implementation is still a separate, gated ``centaur_implement`` call. On the
    exhausted path it stays ``draft`` with the unresolved reviewer findings recorded for the human.
    """
    assert ctx.state.content is not None
    review = ctx.state.review
    approved = review is not None and review.approved
    now = plans.utc_timestamp()
    status = plans.PLAN_STATUS_APPROVED if approved else plans.PLAN_STATUS_DRAFT
    stored = _write_plan(
        ctx,
        plans.StoredPlan(
            task_id=ctx.state.task_id,
            target_branch=ctx.state.target_branch,
            status=status,
            author=ctx.deps.settings.author,
            created=ctx.state.created or now,
            modified=now,
            plan_commit=ctx.state.plan_commit,
            content=ctx.state.content,
            unresolved_review=ctx.state.unresolved_review,
        ),
    )
    await _remove_worktree(ctx)
    return PlanResult(
        mode=PlanMode.DRAFT,
        status="approved" if approved else "needs_review",
        task_id=ctx.state.task_id,
        target_branch=ctx.state.target_branch,
        plan_markdown=plans.render_plan(stored, ctx.state.requirements),
        trace_id=ctx.state.trace_id,
        plan_commit=ctx.state.plan_commit,
        review_iterations=ctx.state.review_iterations,
        review_verdict=(review.verdict if review is not None else ""),
        unresolved_findings=len(ctx.state.unresolved_review),
    )


async def _revise(ctx: PlanCtx) -> PlanResult:
    """User-initiated revise: run the planner on feedback, rewrite the plan symmetrically. Terminal.

    This is the HUMAN's revise (a follow-up call), distinct from the draft's internal review loop;
    it does not run the reviewer. The model gets the current plan as its ``render_plan`` markdown
    view (Requirements omitted — they are pinned separately) and returns typed ``PlanContent``, so a
    revise rewrites typed fields; the markdown is never parsed back. Its own ephemeral worktree (no
    loop here).
    """
    stored = _read_plan(ctx)
    await _ensure_worktree(ctx)
    try:
        content, _ = await _run_agent_turn(
            ctx,
            mode=PlanMode.REVISE,
            profile=_planner_profile(ctx),
            output_model=plans.PlanContent,
            history="",
            current_plan=plans.render_plan(stored, include_requirements=False),
        )
    finally:
        await _remove_worktree(ctx)
    updated = _write_plan(
        ctx,
        stored.model_copy(
            update={
                "content": content,
                "modified": plans.utc_timestamp(),
                "plan_commit": ctx.state.plan_commit or stored.plan_commit,
            }
        ),
    )
    return _review_result(ctx, PlanMode.REVISE, updated)


async def _approve(ctx: PlanCtx) -> PlanResult:
    """Flip the plan row to ``approved`` (local only; no git, no PR). Terminal step.

    Approval is the human gate between "plan looks good" and "go build it": it only changes the
    plan's ``status`` on the same ``state.db`` row as the content it approves (they cannot desync),
    which ``centaur_implement`` checks before starting a fresh run.
    """
    stored = _read_plan(ctx)
    approved = _write_plan(
        ctx,
        stored.model_copy(
            update={"status": plans.PLAN_STATUS_APPROVED, "modified": plans.utc_timestamp()}
        ),
    )
    _annotate_call(ctx)
    return PlanResult(
        mode=PlanMode.APPROVE,
        status="approved",
        task_id=ctx.state.task_id,
        target_branch=ctx.state.target_branch,
        plan_markdown=plans.render_plan(approved, ctx.state.requirements),
    )


@dataclass(frozen=True)
class _ModelProfile:
    """Which agent a plan turn runs: the planner or the reviewer.

    Everything else (model transport, worktree + context-repo mounts, scratch) is identical; the
    turn's budget is resolved from ``config_agent`` by the shared ``Settings.turn_budget``.
    """

    agent: str  # "planner" | "reviewer" (toollog attribute + error text)
    config_agent: AgentName  # the config key the model + budget resolve from
    model_id: str
    # The configured effective effort (agent field, else [llm].default_reasoning), sent as the
    # generic thinking setting.
    reasoning: ReasoningEffort | None = None


def _profile_for(ctx: PlanCtx, agent: str, name: str) -> _ModelProfile:
    """Build a turn profile from the agent's fully-resolved per-turn config (defaults<-override)."""
    rc = ctx.deps.settings.resolved_model_config(cast("AgentName", agent))
    return _ModelProfile(
        agent=name,
        config_agent=cast("AgentName", agent),
        model_id=rc.model,
        reasoning=rc.reasoning,
    )


def _planner_profile(ctx: PlanCtx) -> _ModelProfile:
    return _profile_for(ctx, "plan.planner", "planner")


def _reviewer_profile(ctx: PlanCtx) -> _ModelProfile:
    return _profile_for(ctx, "plan.reviewer", "reviewer")


async def _ensure_worktree(ctx: PlanCtx) -> workspace.Worktree:
    """Create the shared read-only grounding checkout for this draft, if not already made.

    One detached checkout off the current base, reused by every turn of the draft+review loop so the
    planner and reviewer ground on the IDENTICAL commit. Detached (no branch) + unique uuid path, so
    the planner never writes here and concurrent plan runs never collide. The context-repo
    checkouts (see :func:`create_context_checkouts`) are created alongside, shared the same way.
    """
    if ctx.state.worktree is not None:
        return ctx.state.worktree
    settings = ctx.deps.settings
    worktree = await asyncio.to_thread(
        _create_target_worktree, settings, ctx.state.target_repo, ctx.state.target_branch or None
    )
    ctx.state.worktree = worktree
    ctx.state.plan_commit = worktree.head_sha
    ctx.state.context_checkouts = await asyncio.to_thread(create_context_checkouts, settings)
    return worktree


def _remote_default_branch(settings: Settings, remote: str) -> str:
    """:func:`workspace.remote_default_branch` as the target repo's identity profile."""
    identity = workspace.resolve_identity(settings.identities, remote)
    return workspace.remote_default_branch(remote, identity=identity)


def _create_target_worktree(
    settings: Settings, remote: str, base: str | None
) -> workspace.Worktree:
    """The grounding checkout of the target repo, synced as its identity profile."""
    return workspace.create_worktree(
        remote,
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        locks_dir=settings.state_dir / "locks",
        base=base,
        identity=workspace.resolve_identity(settings.identities, remote),
    )


async def _remove_worktree(ctx: PlanCtx) -> None:
    """Remove the shared grounding checkouts once the draft loop ends (best-effort, idempotent)."""
    checkouts, ctx.state.context_checkouts = ctx.state.context_checkouts, ()
    worktree, ctx.state.worktree = ctx.state.worktree, None
    await asyncio.to_thread(remove_context_checkouts, checkouts)
    if worktree is not None:
        await asyncio.to_thread(workspace.remove_worktree, worktree)


def create_context_checkouts(settings: Settings) -> tuple[tuple[str, workspace.Worktree], ...]:
    """Shallow, read-only, mirror-backed checkouts of ``settings.context_repos``: ``(entry, tree)``.

    Each entry (a clone URL or ``host/org/repo`` ref, resolved by :func:`workspace.context_remote`)
    becomes a detached depth-1 clone of the default branch via the usual mirror/worktree machinery.
    Context grounding is optional: an entry that fails to resolve or clone is logged as a warning
    and skipped, never failing the run. The caller removes them with
    :func:`remove_context_checkouts`. Each context remote resolves its own identity profile, used
    only for the transport of its clone and fetch.
    """
    checkouts: list[tuple[str, workspace.Worktree]] = []
    for entry in settings.context_repos:
        try:
            remote = workspace.context_remote(entry)
            tree = workspace.create_worktree(
                remote,
                repos_dir=settings.repos_dir,
                worktrees_dir=settings.worktrees_dir,
                locks_dir=settings.state_dir / "locks",
                shallow=True,
                identity=workspace.resolve_identity(settings.identities, remote),
            )
        except (workspace.GitError, ValueError, OSError) as exc:
            _log.warning("skipping context repo %s: could not clone it (%s)", entry, exc)
            continue
        checkouts.append((entry, tree))
    return tuple(checkouts)


def remove_context_checkouts(checkouts: tuple[tuple[str, workspace.Worktree], ...]) -> None:
    """Remove context-repo checkouts (best-effort, like :func:`workspace.remove_worktree`)."""
    for _, tree in checkouts:
        workspace.remove_worktree(tree)


def context_repos_payload(
    checkouts: tuple[tuple[str, workspace.Worktree], ...],
) -> list[dict[str, str]]:
    """The payload's ``context_repos`` entries (repo name + checkout path) for the child."""
    return [{"repo": entry, "path": str(tree.path)} for entry, tree in checkouts]


def _review_feedback_text(review: plans.PlanReview) -> str:
    """The reviewer's findings + answered questions as planner-facing feedback for a replan."""
    lines: list[str] = [review.summary.strip()] if review.summary.strip() else []
    if review.findings:
        lines.append("\nRequired changes:")
        lines += [
            f"- {f.observation} -> {f.suggestion}" + (f" ({f.location})" if f.location else "")
            for f in review.findings
        ]
    if review.answered_questions:
        lines.append("\nAnswers to open questions (fold these in and drop the resolved questions):")
        lines += [f"- {qa}" for qa in review.answered_questions]
    return "\n".join(lines)


def _plan_view(ctx: PlanCtx, content: plans.PlanContent | None) -> str:
    """The in-flight plan as its markdown view for a review/revise ``<plan_under_review>``.

    Rendered via :func:`plans.render_plan` over a transient (never persisted) :class:`StoredPlan`,
    with the Requirements section omitted: the child pins the AC separately under
    ``<requirements>``. Empty when there is no content yet.
    """
    if content is None:
        return ""
    transient = plans.StoredPlan(
        task_id=ctx.state.task_id, target_branch=ctx.state.target_branch, content=content
    )
    return plans.render_plan(transient, include_requirements=False)


async def _run_agent_turn(
    ctx: PlanCtx,
    *,
    mode: PlanMode,
    profile: _ModelProfile,
    output_model: type[Any],
    history: str,
    current_plan: str = "",
    context_override: str | None = None,
    internal_replan: bool = False,
) -> tuple[Any, str]:
    """Run one sandboxed planner/reviewer turn over the shared worktree; return (output, history).

    ``profile`` selects the model + budgets (planner vs reviewer); ``output_model`` is the typed
    result class the child returns (``PlanContent`` or ``PlanReview``); ``history`` is this agent's
    prior serialized message history (``""`` on the first turn), threaded in and returned updated so
    the parent persists it across loop iterations. ``context_override`` replaces the requester
    context for the prompt (used to feed reviewer feedback into a replan). ``internal_replan`` marks
    the draft loop's own replan turn (also ``REVISE``-moded, so otherwise indistinguishable from a
    user revise) so reflect doesn't count it as a separate outer invocation.
    """
    runner = ctx.deps.runner
    if runner is None:
        raise SandboxError("no sandbox runner is available for a planner turn")
    worktree = await _ensure_worktree(ctx)
    settings = ctx.deps.settings
    obs = settings.observability
    # The model descriptor (payload) + endpoint/key (child env); the child builds the model and
    # resolves its window/output budget from pydantic-ai.
    mt = settings.model_turn(profile.config_agent)
    budget = settings.turn_budget(profile.config_agent, mt)
    checkouts = ctx.state.context_checkouts
    turn = AgentTurn(
        module="centaur.agents.planner.child",
        model_base_url=mt.base_url,
        model_api_key=mt.api_key,
        # The target checkout first, then the read-only context-repo checkouts (no write roots).
        read_roots=(worktree.path, *(tree.path for _, tree in checkouts)),
        target_worktree=worktree.path,
        otlp_endpoint=settings.phoenix_endpoint if obs.enabled else None,
        otlp_port=obs.port if obs.enabled else None,
        otlp_project=obs.project_name,
        **budget.turn_kwargs,
    )
    # The sandbox-protocol prompt section, rendered from the SAME resolved policy the runner
    # enforces (derived hosts = the model backend hosts). One source of truth.
    sandbox_protocol = runner.policy.describe(derived_hosts=settings.model_hosts)
    payload = {
        "mode": mode.value,
        "context": context_override if context_override is not None else ctx.state.context,
        "task_id": ctx.state.task_id,
        "target_repo": ctx.state.target_repo,
        "target_branch": ctx.state.target_branch,
        "current_plan": current_plan,
        # The authoritative requirements, rendered by the parent (text for the prompt, plus the
        # structured dump). Empty when absent (the tool's REQUIREMENTS gate prevents that).
        "requirements": (
            render_requirements_prompt(ctx.state.requirements) if ctx.state.requirements else ""
        ),
        "requirements_data": (
            ctx.state.requirements.model_dump() if ctx.state.requirements else None
        ),
        "sandbox_protocol": sandbox_protocol,
        "context_repos": context_repos_payload(checkouts),
        # This agent's prior history, threaded across loop iterations (empty on the first turn).
        "message_history": history or None,
        "model": budget.model_block,
    }
    scratch_root = settings.state_dir / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="centaur-plan-", dir=scratch_root))
    timer = toollog.TurnTimer()
    try:
        result = await asyncio.to_thread(runner.run, turn, payload, scratch=scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if not result.ok or result.result is None:
        detail = result.stderr.strip() or f"exit code {result.exit_code}"
        _record_turn(
            ctx,
            mode,
            profile,
            result,
            timer,
            status="error",
            error=detail,
            internal_replan=internal_replan,
            reasoning_effort=mt.descriptor["thinking"],
        )
        raise SandboxError(f"{profile.agent} turn ({mode.value}) failed: {detail}")
    # Pop the reserved keys the child attached (trace id + updated history) before validation.
    data = dict(result.result)
    ctx.state.trace_id = str(data.pop("_trace_id", "") or "")
    updated_history = str(data.pop("_message_history", "") or "")
    try:
        output = output_model.model_validate(data)
    except ValueError as exc:
        _record_turn(
            ctx,
            mode,
            profile,
            result,
            timer,
            status="error",
            error=f"invalid: {exc}",
            internal_replan=internal_replan,
            reasoning_effort=mt.descriptor["thinking"],
        )
        raise SandboxError(
            f"{profile.agent} turn ({mode.value}) returned invalid output: {exc}"
        ) from exc
    _record_turn(
        ctx,
        mode,
        profile,
        result,
        timer,
        status="ok",
        internal_replan=internal_replan,
        reasoning_effort=mt.descriptor["thinking"],
    )
    return output, updated_history


def _record_turn(
    ctx: PlanCtx,
    mode: PlanMode,
    profile: _ModelProfile,
    result: AgentTurnResult,
    timer: toollog.TurnTimer,
    *,
    status: str,
    error: str | None = None,
    internal_replan: bool = False,
    reasoning_effort: ReasoningEffort | None = None,
) -> None:
    """Assemble a :class:`toollog.TurnRecord` from this turn and persist it. Never raises.

    Merges the three observability layers: model metrics + messages the child wrote
    (``result.metrics``, mapped onto the turnlog columns and messagelog rows), nono's per-exec
    sandbox diagnostics (``result.diagnostics``), and the parent's graph context (mode/agent/
    task/repo/grounded commit/status/timing). Best-effort: a telemetry failure must never fail
    the plan turn. ``profile`` names which agent (planner/reviewer) and its budgets;
    ``reasoning_effort`` is the effort sent (the generic thinking setting), recorded so toollog
    can correlate it with ``reasoning_tokens``.
    """
    settings = ctx.deps.settings
    metrics = result.metrics or {}
    runner = ctx.deps.runner
    rc = settings.resolved_model_config(profile.config_agent)
    _annotate_call(ctx)
    toollog.record_turn_safe(
        settings.toollog_db,
        status=status,
        model=profile.model_id,
        metrics=metrics,
        duration_ms=timer.elapsed_ms(),
        sandbox=lambda: (
            toollog.sandbox_attributes(
                runner.policy, derived_hosts=settings.model_hosts, host=host_profile()
            )
            if runner is not None
            else None
        ),
        # Everything plan-specific -> the queryable attributes blob.
        attributes=lambda: {
            "mode": mode.value,
            "agent": profile.agent,
            # Marks the draft loop's own replan (REVISE-moded) so it is distinguishable from a
            # user-initiated revise; absent for every other turn.
            "internal_replan": internal_replan,
            "review_iteration": ctx.state.review_iterations or None,
            **_plan_identity(ctx),
            "plan_commit": ctx.state.plan_commit or None,
            "trace_id": ctx.state.trace_id or None,
            "error": error,
            "exit_code": result.exit_code,
            "request_limit": rc.request_limit,
            "soft_request_limit": rc.request_soft_limit,
            "model_id": profile.model_id,
            "reasoning_effort": reasoning_effort,
            "diagnostics": result.diagnostics,
        },
        retention_days=settings.toollog.message_retention_days,
    )


def _plan_identity(ctx: PlanCtx) -> dict[str, str | None]:
    """The plan's identity attributes, shared by the tool call and its turns."""
    return {
        "task_id": ctx.state.task_id or None,
        "target_repo": ctx.state.target_repo or None,
        "repo_key": _repo_key(ctx),
        "target_branch": ctx.state.target_branch or None,
    }


def _annotate_call(ctx: PlanCtx) -> None:
    """Add the plan identity known so far to the enclosing tool call's toollog attributes.

    Draft learns its ``repo_key``/``target_branch`` (and revise/approve their ``target_repo``) only
    inside the graph, so the graph fills them in on the call. Never raises.
    """
    try:
        call = toollog.current_tool_call()
        if call is not None:
            call.attributes.update({k: v for k, v in _plan_identity(ctx).items() if v})
    except Exception:  # noqa: BLE001 - telemetry is best-effort; never fail the turn over it
        pass


def _repo_key(ctx: PlanCtx) -> str | None:
    """The normalized repo key for toollog rows (the state's, else derived from target_repo)."""
    if ctx.state.repo_key:
        return ctx.state.repo_key
    return workspace.repo_name(ctx.state.target_repo) if ctx.state.target_repo else None


def _review_result(ctx: PlanCtx, mode: PlanMode, stored: plans.StoredPlan) -> PlanResult:
    return PlanResult(
        mode=mode,
        status="needs_review",
        task_id=ctx.state.task_id,
        target_branch=ctx.state.target_branch,
        plan_markdown=plans.render_plan(stored, ctx.state.requirements),
        trace_id=ctx.state.trace_id,
        plan_commit=ctx.state.plan_commit,
    )


def _read_plan(ctx: PlanCtx) -> plans.StoredPlan:
    """The canonical plan for this task from the ``state.db`` plan row; raise if absent."""
    stored = state.get_plan(ctx.deps.settings.state_db, ctx.state.task_id)
    if stored is None:
        raise FileNotFoundError(f"no plan found for {ctx.state.task_id}")
    return stored


def _write_plan(ctx: PlanCtx, stored: plans.StoredPlan) -> plans.StoredPlan:
    """Upsert the canonical plan row in ``state.db`` (authoritative); return the stored plan.

    The ``plan`` row is the source of truth revise reads back; :func:`plans.render_plan` renders a
    markdown VIEW from it for the caller, never parsed. Returns the stored plan (timestamps filled)
    so callers can render the saved state.
    """
    return state.put_plan(ctx.deps.settings.state_db, stored)


def build_plan_graph() -> Graph:
    """Assemble the plan graph: topology declared in one place, node bodies defined above.

    The whole flow is readable here, start to finish — all local, no git::

        start -> prepare -> ┐ (draft)   -> draft -> review -> review_outcome ─┐
                            |                           ^ (changes,<max)      |
                            |                 replan <──┘                      |
                            |                   └> review  (approve|exhausted)┘
                            |                              └> finalize_draft -> End
                            ├ (revise)  -> revise  -> End(needs_review)
                            └ (approve) -> approve -> End(approved)

    ``prepare`` returns a mode discriminator and the decision node routes on its type. A DRAFT runs
    the internal planner<->reviewer review loop (``draft -> review -> review_outcome -> {replan ->
    review | finalize_draft}``); user-facing ``revise``/``approve`` are single terminal steps.
    """
    g: GraphBuilder = GraphBuilder(
        name="centaur_plan",
        state_type=PlanState,
        deps_type=PlanDeps,
        input_type=type(None),
        output_type=PlanResult,
    )

    prepare = g.step(_prepare, node_id="prepare")
    draft = g.step(_draft, node_id="draft")
    review = g.step(_review, node_id="review")
    review_outcome = g.step(_review_outcome, node_id="review_outcome")
    replan = g.step(_replan, node_id="replan")
    finalize_draft = g.step(_finalize_draft, node_id="finalize_draft")
    revise = g.step(_revise, node_id="revise")
    approve = g.step(_approve, node_id="approve")

    g.add(
        g.edge_from(g.start_node).to(prepare),
        g.edge_from(prepare).to(
            g.decision()
            .branch(g.match(_ToDraft).to(draft))
            .branch(g.match(_ToRevise).to(revise))
            .branch(g.match(_ToApprove).to(approve))
        ),
        g.edge_from(draft).to(
            g.decision()
            .branch(g.match(_ToReview).to(review))
            .branch(g.match(_SkipReview).to(finalize_draft))
        ),
        g.edge_from(review).to(review_outcome),
        g.edge_from(review_outcome).to(
            g.decision()
            .branch(g.match(_NeedsChanges).to(replan))
            .branch(g.match(_Approved).to(finalize_draft))
        ),
        g.edge_from(replan).to(review),
        g.edge_from(finalize_draft).to(g.end_node),
        g.edge_from(revise).to(g.end_node),
        g.edge_from(approve).to(g.end_node),
    )
    return g.build()
