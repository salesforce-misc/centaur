"""`centaur_verify`: run the repo's own checks against a work session and judge it against a rubric.

verify is the executable, authoritative verification step of the software factory. It is
``task_id``-first: the target repo comes from the task's manifest (or, for verify-by-PR on a
task with no manifest, from the ``pr_url``). ``@requires(WORK_SESSION)`` attaches it to the work
session (reusing the local checkout, or reconstructing it from the remote / a PR) under the task's
session lock; it then RUNS the project's own discovered check
commands over a WRITABLE sandbox, and judges the change against an explicit rubric — exactly the
task's requirements acceptance criteria (``AC-N``, from state.db's ``requirements`` row).
``context`` is focus hints only (never parsed into criteria) and there is no plan fallback; with no
requirements row (verify-by-PR without a manifest) the judgment is explicitly unguided. The verdict
carries the objective evidence it ran; it is NOT persisted on the manifest (the verdict is a
projection) — the full typed verdict goes into the tool's toollog ``result``, which ``centaur_land``
/ the work-state projection read back, and a turnlog row is recorded.

verify never pushes and never commits tracked content; it reads and runs. It is registered
``task=True`` (a real, costed turn: it installs deps and runs the suite, like implement). The
writable verify turn runs in the implement-profile sandbox; git credentials stay in the parent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from centaur import plans, workspace
from centaur.config import Settings, load_settings
from centaur.sandbox import AgentTurnRunner
from centaur.sandbox.buildenv import prepare_build_credentials
from centaur.toollog import current_tool_call
from centaur.tools._requires import Resource, current_session, requires, resolve_session_manifest
from centaur.tools._trace import trace
from centaur.workflows.verify import VerifyDeps, VerifyInputs, VerifyResultOut, run_verify


def _attributes(settings: Settings, args: dict[str, Any]) -> dict[str, object]:
    """verify's row attributes at entry: the repo (resolved from the manifest or the PR).

    Resolved here (best-effort) so the entry ``pending`` row and the final row carry the same repo
    attributes. A task with neither a manifest nor a ``pr_url`` leaves the repo attributes out
    (the body then raises, recording an ``error`` row).
    """
    attrs: dict[str, object] = {}
    try:
        target_repo = resolve_session_manifest(
            settings, str(args.get("task_id") or ""), str(args.get("pr_url") or "").strip()
        ).target_repo
    except ValueError:
        return attrs
    attrs["repo_key"] = workspace.repo_name(target_repo)
    attrs["target_repo"] = target_repo
    return attrs


@trace("centaur_verify", manifest_arg="task_id", attributes=_attributes)
@requires(Resource.WORK_SESSION, pr_url_arg="pr_url")
async def centaur_verify(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
    context: Annotated[
        str,
        Field(
            default="",
            description=(
                "Optional focus hints for the verifier (e.g. areas to look at). Never parsed "
                "into criteria: the rubric is always the task's requirements acceptance "
                "criteria (AC-N), recorded via centaur_manifest_create. With no "
                "requirements (verify-by-PR without a manifest) the judgment is explicitly "
                "unguided."
            ),
        ),
    ] = "",
    pr_url: Annotated[
        str,
        Field(
            default="",
            description=(
                "Verify a specific PR: resolve its head/base branches and reconstruct the session "
                "from the PR head. Use this to 'just verify a PR' without a local session. Must "
                "be https://<host>/<owner>/<repo>/pull/<number>. For an existing task its "
                "host must match the target repository's GitHub host."
            ),
        ),
    ] = "",
) -> dict[str, object]:
    """Run the repo's checks against the work session and judge it against a rubric.

    ``@requires(WORK_SESSION, pr_url_arg="pr_url")`` resolves and injects the work session, INSIDE
    the toollog scope: a non-empty ``pr_url`` must be
    ``https://<host>/<owner>/<repo>/pull/<number>`` (checked before any gh or git call), then the
    manifest (the task's, refused if abandoned; with no manifest a ``pr_url``
    is required and the repo derived from it), then the task's session lock (held for the whole
    run; a busy lock fails fast), then the checkout, opened on the PR's base branch when a
    ``pr_url`` is given (verify-by-PR reconstructs the session), else with no base. ``@trace``
    writes one ``toollog`` row (its ``result`` is the returned payload, with the full typed verdict
    so ``land`` can read it back), opened around the whole body, so the fallible setup (repo
    resolution, session lock and open, runner build) records a ``status=error`` row; the verify
    turn is a ``turnlog`` row under its ``tool_uuid``.
    """
    settings = load_settings()
    session = current_session()
    inputs = VerifyInputs(
        target_repo=session.manifest.target_repo,
        task_id=session.manifest.task_id,
        context=context,
    )

    # A dedicated writable runner on the implement profile (verify executes the suite), torn down
    # when the run ends.
    runner = _implement_runner(settings, session.worktree.path)
    try:
        result: VerifyResultOut = await run_verify(
            inputs, session, VerifyDeps(settings=settings, runner=runner)
        )
    finally:
        runner.close()

    call = current_tool_call()
    if call is not None:
        call.status = result.status
    return {
        "status": result.status,
        "task_id": result.task_id,
        "verdict": result.verdict,
        "criteria": [c.model_dump() for c in result.criteria],
        "checks_passed": result.checks_passed,
        "checks_total": result.checks_total,
        "findings": result.findings,
        "trace_id": result.trace_id,
        # The full typed verdict, so land can read the latest verify back from the event log
        # (the verdict is a projection, not a stored manifest field).
        "verify_result": result.result.model_dump() if result.result is not None else None,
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
