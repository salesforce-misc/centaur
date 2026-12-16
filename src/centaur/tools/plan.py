"""`centaur_plan`: draft, revise, or approve an implementation plan.

Human review happens between calls, not inside one, so the tool needs no elicitation. The tool is
``task_id``-first (consistent with implement/verify/land) — the canonical plan is a durable
``state.db`` ``plan`` row keyed by the task, not a file, so there is no plan path to pass back.
Plan is NOT a creation point: the task's manifest (``target_repo`` binding) and its
requirements (description + typed acceptance criteria) must already exist — created by
``centaur_manifest_create``. The requirements are the authoritative input to every planner
and reviewer turn; ``context`` is only focus hints / feedback.

- **Draft** — ``centaur_plan(task_id, context="")`` when no ``plan`` row exists: writes a new
  ``plan`` row (``status=draft``) and RETURNS the rendered plan markdown so the user reads it
  without a file. The branch is the manifest's ``target_branch``, else the target repo's default
  branch. No git, no clone.
- **Revise** — ``centaur_plan(task_id, context=<feedback>)`` when a ``plan`` row exists: reads it,
  feeds its ``content`` to the model, and writes it back symmetrically (typed in, typed out).
  Feedback is required. Returns the rendered markdown.
- **Approve** — ``centaur_plan(task_id, approve=True)`` flips the row's ``status`` to ``approved``
  (no git, no PR). Approval gates ``centaur_implement``: a fresh implement run from an unapproved
  plan is refused.

The whole flow is local — no git, no clone, no PR. The tool is registered with ``task=True`` so a
tasks-capable client runs it as a background task (past its request timeout); other clients fall
through to synchronous execution unchanged.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from centaur import plans, workspace
from centaur import state as state_store
from centaur.config import Settings, load_settings
from centaur.sandbox import AgentTurnRunner
from centaur.tools._requires import (
    Resource,
    current_manifest,
    current_requirements,
    requires,
)
from centaur.tools._trace import trace
from centaur.workflows.plan import (
    PlanDeps,
    PlanMode,
    PlanResult,
    PlanState,
    build_plan_graph,
    remove_context_checkouts,
)


def _plan_manifest_id(_settings: Settings, args: dict[str, Any]) -> str | None:
    """The plan row's ``manifest_id``: the task in every mode (the handle for the plan)."""
    return str(args.get("task_id") or "") or None


def _plan_mode(settings: Settings, args: dict[str, Any]) -> PlanMode:
    """The mode a call runs in: approve wins; else an existing plan row is a revise, else a
    draft."""
    if args.get("approve"):
        return PlanMode.APPROVE
    task_id = str(args.get("task_id") or "")
    if task_id and state_store.get_plan(settings.state_db, task_id) is not None:
        return PlanMode.REVISE
    return PlanMode.DRAFT


def _plan_attributes(settings: Settings, args: dict[str, Any]) -> dict[str, object]:
    """The plan row's entry attributes: the mode + identity from the (already-required) manifest."""
    attrs: dict[str, object] = {
        "mode": _plan_mode(settings, args).value,
        "task_id": (args.get("task_id") or None),
    }
    task_id = str(args.get("task_id") or "")
    manifest = state_store.get_manifest(settings.state_db, task_id) if task_id else None
    if manifest is not None:
        attrs["target_repo"] = manifest.target_repo
        attrs["repo_key"] = manifest.repo_key
        attrs["target_branch"] = manifest.target_branch or None
    return attrs


@requires(Resource.ACTIVE_MANIFEST)
@trace("centaur_plan", manifest_id=_plan_manifest_id, attributes=_plan_attributes)
@requires(Resource.REQUIREMENTS)
async def centaur_plan(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
    context: Annotated[
        str,
        Field(
            default="",
            description=(
                "Draft (no plan yet): optional focus hints layered on the task's "
                "requirements. Revise (a plan exists): the follow-up feedback to apply (required). "
                "Ignored when approve=true."
            ),
        ),
    ] = "",
    approve: Annotated[
        bool,
        Field(
            default=False,
            description=(
                "Approve the plan for this task: flip its status to 'approved' locally (no "
                "git/PR). Gates centaur_implement."
            ),
        ),
    ] = False,
) -> dict[str, object]:
    """Draft a new plan, revise one with feedback, or approve one (local status flip).

    ``@requires(ACTIVE_MANIFEST)`` resolves and injects the manifest row BEFORE the toollog scope (a
    missing or abandoned manifest fails with no row); ``@requires(REQUIREMENTS)`` resolves and
    injects the requirements row (at least one AC) INSIDE it (an ``error`` row). ``@trace`` writes
    one ``toollog`` row per call (its ``result`` is the returned payload), opened around the whole
    body — so a setup failure records a ``status=error`` row and the draft/revise planner and
    reviewer turns are ``turnlog`` rows under that call's ``tool_uuid``. toollog.status is the
    call-outcome column (ok/error), uniform across every tool; the plan's DOMAIN status
    (approved/needs_review) is distinct and lives in result["status"], not that column.
    """
    settings = load_settings()
    manifest = current_manifest()
    requirements = current_requirements()
    task_id = manifest.task_id
    mode = _plan_mode(settings, {"task_id": task_id, "approve": approve})
    if mode is PlanMode.REVISE and not context.strip():
        raise ValueError("context (feedback) is required to revise a plan")
    state = PlanState(
        mode=mode,
        context=context,
        target_repo=manifest.target_repo,
        task_id=task_id,
        # A draft plans against the manifest's pinned branch (else the default branch, resolved
        # in the graph); revise/approve reuse the stored plan's branch.
        target_branch=manifest.target_branch,
        repo_key=manifest.repo_key,
        requirements=requirements,
    )

    # Draft/revise run a sandboxed model turn and need the sandbox proxy; approve runs no turn.
    runner = None
    if state.mode is not PlanMode.APPROVE:
        # Pin the proxy to the derived hosts (the model backend hosts) plus the plan's additive
        # egress/loopback policy. The planner default is tight (no extra egress/loopback).
        runner = AgentTurnRunner(*settings.model_hosts, policy=settings.sandbox.resolve("plan"))
    try:
        result: PlanResult = await build_plan_graph().run(
            inputs=None,
            state=state,
            deps=PlanDeps(settings=settings, runner=runner),
        )
    finally:
        if runner is not None:
            runner.close()
        # Defensive cleanup: the draft review loop's terminal nodes remove the shared grounding
        # checkouts, but an error mid-loop may leave them; the mirrors are untouched.
        remove_context_checkouts(state.context_checkouts)
        if state.worktree is not None:
            workspace.remove_worktree(state.worktree)
    return {
        "mode": result.mode.value,
        "status": result.status,
        "task_id": result.task_id,
        "target_branch": result.target_branch,
        # The plan rendered as markdown (a VIEW of the canonical state.db row, never parsed back),
        # so the user reads the plan without a file. Call centaur_plan again (task_id-first) to
        # revise or approve; centaur_implement(task_id=...) builds it once approved.
        "plan_markdown": result.plan_markdown,
        # Phoenix trace id of this planner turn, for correlating the run in observability.
        "trace_id": result.trace_id,
        # Target-repo commit the plan was grounded against (for drift reasoning at implementation).
        "plan_commit": result.plan_commit,
        # Draft review-loop outcome (0/empty for revise/approve).
        "review_iterations": result.review_iterations,
        "review_verdict": result.review_verdict,
        "unresolved_findings": result.unresolved_findings,
    }
