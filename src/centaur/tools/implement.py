"""`centaur_implement`: turn an approved plan (plus steering context) into an implemented change.

implement is **mode-less** and plan-driven. It requires an **approved** plan (from ``centaur_plan``)
— approval is the human gate before any code is written. It attaches to the **work session** for
``(task_id, repo)`` (a persistent, reusable checkout shared with ``centaur_verify`` /
``centaur_land`` — see AGENTS.md), discovers the repo's build/test entry points, (optionally) writes
tests first, implements, and self-reviews (looping up to ``[implement].max_review_loops``), then
commits the change LOCALLY onto the session branch.

``context`` is free-form steering layered on top of the plan — this is where the top-level harness
feeds verify findings or PR review-comment text on a re-run (implement has no follow-up mode and
does no GitHub round-trip itself).

implement **never pushes and never opens a PR** — that is ``centaur_land``'s sole job. It can be run
repeatedly against the same work session (straight from the plan, or with added context), each run
advancing the same checkout. Registered ``task=True`` (long-running: several sandboxed agent turns).
The coder turns run in a WRITABLE sandbox; git credentials stay in the parent (it commits locally).

implement is ``task_id``-first: ``@requires`` resolves the task's manifest (created earlier by
``centaur_manifest_create``), the approved plan (the ``state.db`` ``plan`` row keyed by the task),
the requirements, the session lock and the work session, and injects them into the body — the
caller supplies none of them.

The repo's build/test entry points (a terse ``RepoGuide``) are repo-stable, so implement caches them
across tasks (keyed by repo, in state.db's ``repo_guide`` table; see
``[implement].discover_cache``): a fresh task or a reconstructed session skips the expensive
holistic discovery and runs only a cheap warmup turn to warm the cold worktree. Pass
``rediscover=true`` to force a fresh full discovery (and overwrite the cache) when the repo's
toolchain has changed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from centaur import plans, state
from centaur.config import Settings, load_settings
from centaur.sandbox import AgentTurnRunner
from centaur.sandbox.buildenv import prepare_build_credentials
from centaur.toollog import current_tool_call
from centaur.tools._requires import (
    Resource,
    current_manifest,
    current_plan,
    current_requirements,
    current_session,
    requires,
)
from centaur.tools._trace import trace
from centaur.workflows.implement import (
    ImplementDeps,
    ImplementResultOut,
    ImplementState,
    build_implement_graph,
)


def _attributes(settings: Settings, args: dict[str, Any]) -> dict[str, object]:
    """implement's row repo attributes at entry, read from the (already-required) manifest."""
    task_id = str(args.get("task_id") or "")
    manifest = state.get_manifest(settings.state_db, task_id) if task_id else None
    if manifest is None:
        return {}
    return {"repo_key": manifest.repo_key, "target_repo": manifest.target_repo}


@requires(Resource.ACTIVE_MANIFEST)
@trace("centaur_implement", manifest_arg="task_id", attributes=_attributes)
@requires(Resource.APPROVED_PLAN, Resource.REQUIREMENTS, Resource.WORK_SESSION, pin_base=True)
async def centaur_implement(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
    context: Annotated[
        str,
        Field(
            default="",
            description=(
                "Free-form steering layered on the plan and the task's requirements (the "
                "definition of done). The harness feeds verify findings or PR review-comment text "
                "here on a re-run; implement has no follow-up mode of its own."
            ),
        ),
    ] = "",
    rediscover: Annotated[
        bool,
        Field(
            default=False,
            description=(
                "Force a fresh FULL repo discovery + environment warmup even when a cached repo "
                "guide exists, overwriting the cache. Use when the repo's build/test toolchain has "
                "changed; otherwise implement reuses the cached guide (keyed by repo) and only "
                "warms the worktree."
            ),
        ),
    ] = False,
) -> dict[str, object]:
    """Implement an approved plan on the work session (mode-less; commits locally, never pushes).

    Everything the run needs is resolved and injected by ``@requires``: the task's manifest
    (``ACTIVE_MANIFEST``, OUTSIDE the toollog scope — a missing or abandoned one fails with no row),
    and, INSIDE the scope (a failure records an ``error`` row), the approved plan from the
    ``state.db`` plan row (``APPROVED_PLAN``, the approval gate), the task's requirements
    (``REQUIREMENTS``: a row with at least one AC — the definition of done, rendered into every
    coder/review turn) and the work session (``WORK_SESSION``: the task's session lock, held for
    the whole run — a busy lock fails fast — then the checkout opened on the manifest's pinned
    ``target_branch``). ``@trace`` writes one ``toollog`` row (its ``result`` is the returned
    payload), opened around the whole body — so the fallible setup (session open, runner build)
    records a ``status=error`` row; each stage turn is a ``turnlog`` row under that call's
    ``tool_uuid``.
    """
    settings = load_settings()
    manifest = current_manifest()
    state_ = ImplementState(
        target_repo=manifest.target_repo,
        task_id=manifest.task_id,
        context=context,
        plan=current_plan(),
        requirements=current_requirements(),
        target_branch=manifest.target_branch,
        rediscover=rediscover,
        session=current_session(),
    )

    runner = _implement_runner(settings, current_session().worktree.path)
    try:
        result: ImplementResultOut = await build_implement_graph().run(
            inputs=None,
            state=state_,
            deps=ImplementDeps(settings=settings, runner=runner),
        )
    finally:
        runner.close()

    call = current_tool_call()
    if call is not None:
        call.status = result.status
    return {
        "status": result.status,
        "task_id": result.task_id,
        "branch": result.branch,
        "committed": result.committed,
        "tests_passed": result.tests_passed,
        "review_verdict": result.review_verdict,
        "unresolved_findings": result.unresolved_findings,
    }


def _implement_runner(settings: Settings, worktree: Path) -> AgentTurnRunner:
    """The implement-profile runner for ``worktree``, with its build credential routes.

    Host Maven/npm/pip credentials become proxy credential routes at runner start (see
    :func:`centaur.sandbox.buildenv.prepare_build_credentials`); the turn never sees them.
    """
    policy = settings.sandbox.resolve("implement")
    routes = prepare_build_credentials(settings, worktree, policy)
    return AgentTurnRunner(
        *settings.model_hosts,
        policy=policy,
        credential_routes=routes,
        build_state_dir=settings.state_dir,
    )
