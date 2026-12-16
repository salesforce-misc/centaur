"""`centaur_land`: push the work session and open its pull request (the sole pusher).

land is the software factory's landing step and the ONLY tool that pushes (see the work-session
spec): implement and verify commit/run locally, land is what makes the change available on the
remote. It is ``task_id``-first: the ``target_repo`` comes from the task's manifest. On the work
session ``@requires(WORK_SESSION)`` opens (under the task's session lock), it commits any
outstanding change with the plan-derived title (from the task's ``plan`` row in state.db), pushes
the branch to ``target_repo``, opens (or updates) the PR, records the result, and removes the local
session (the pushed branch + durable manifest row survive).

The PR target is inferred: when ``gh repo view --json isFork,parent`` reports ``target_repo`` is a
fork, the PR is opened against its parent with a cross-fork ``<fork-owner>:<branch>`` head; a
non-fork (or a ``gh`` error) keeps it within ``target_repo``. The manifest's optional
``pr_base_repo`` overrides inference (a clone URL forces that base repo, ``origin`` stays on the
fork). See :mod:`centaur.workflows.land` for the base-branch rule.

verify is **not** a prerequisite: call land directly to land without running verify. The latest
verify verdict — a projection read back from the toollog event log — is surfaced in the PR body if
present but never gates landing; the operator/harness decides. This is a parent-side tool (no model
turn); registered plainly (it is quick) rather than ``task=True``.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from centaur import plans, state
from centaur.config import Settings, load_settings
from centaur.tools._requires import Resource, current_session, requires
from centaur.tools._trace import trace
from centaur.workflows.land import LandDeps, LandInputs, LandResultOut, run_land


def _attributes(settings: Settings, args: dict[str, Any]) -> dict[str, object]:
    """The land row's repo attributes, read from the (already-validated) manifest at entry."""
    task_id = str(args.get("task_id") or "")
    manifest = state.get_manifest(settings.state_db, task_id) if task_id else None
    if manifest is None:
        return {}
    return {"repo_key": manifest.repo_key, "target_repo": manifest.target_repo}


@requires(Resource.ACTIVE_MANIFEST)
@trace("centaur_land", manifest_arg="task_id", attributes=_attributes)
@requires(Resource.WORK_SESSION)
async def centaur_land(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
) -> dict[str, object]:
    """Commit, push, and open the PR for the work session; then remove the local session.

    ``@requires`` resolves and injects what land needs: the task's manifest (``ACTIVE_MANIFEST``,
    BEFORE the toollog scope, so a missing or abandoned one fails with no row) and, INSIDE the
    scope, the work session (``WORK_SESSION``: the task's session lock, held for the whole run — a
    busy lock fails fast with an ``error`` row — then the checkout, opened with no base). The PR
    title/body come from the ``state.db`` plan row. Returns the branch, PR url, whether land
    committed, the surfaced verify verdict, and the pushed head sha. ``@trace`` writes one
    ``toollog`` row (no turns: land runs no agent) whose ``result`` is the returned payload; the
    workflow adds the session's ``base_sha`` to its attributes via ``current_tool_call()``.
    """
    settings = load_settings()
    session = current_session()
    manifest = session.manifest
    inputs = LandInputs(target_repo=manifest.target_repo, task_id=manifest.task_id)
    result: LandResultOut = await run_land(inputs, session, LandDeps(settings=settings))
    return {
        "status": result.status,
        "task_id": result.task_id,
        "branch": result.branch,
        "pull_request_url": result.pull_request_url,
        "committed": result.committed,
        "verify_verdict": result.verify_verdict,
        "pushed_sha": result.pushed_sha,
    }
