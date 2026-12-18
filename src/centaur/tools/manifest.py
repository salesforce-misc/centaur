"""The manifest tools: ``centaur_manifest_create`` / ``_update`` / ``_get`` / ``_list`` /
``_abandon``.

The spine's discoverability surface. A caller never has to remember which tasks are in flight:
it creates the ``task_id -> repo`` binding once (``manifest_create``), then queries state with
``manifest_get`` / ``manifest_list`` — each returning the durable manifest row PLUS the work-state
PROJECTION computed over the toollog log (see :mod:`centaur.manifest`). ``manifest_abandon`` sets
the manifest row's ``abandoned_at`` (terminal: every tool that mutates or runs the task refuses it
afterwards; use a new task id) and removes the task's local checkout.

The mutation tools report what the call did in a ``state`` field: ``new`` / ``revised`` (create),
``revised`` (update), ``abandoned`` (abandon).

``manifest_create`` does NO git (no mirror sync, no worktree): those stay lazy in
``open_work_session``, so ``base_sha`` stays empty until the first implement/verify/land makes a
tree. It is the cheap, explicit home for the ``target_repo`` binding AND the task's
requirements (description + typed acceptance criteria, named ``AC-N`` by the tool), written as a
SEPARATE authoritative write after the manifest. ``manifest_update`` amends an existing task's
requirements (never its identity) with the same merge. All five tools write their own
toollog rows; state.db writes are AUTHORITATIVE (fatal to the tool on exhausted retries, unlike the
best-effort toollog event log).
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Annotated, Any

from pydantic import Field

from centaur import manifest as projection
from centaur import plans, requirements, state, workspace
from centaur.config import Settings, load_settings
from centaur.requirements import AcceptanceCriterionInput, Requirements
from centaur.tools._requires import (
    Resource,
    current_manifest,
    require_manifest,
    requires,
)
from centaur.tools._trace import trace


def _create_attributes(_settings: Settings, args: dict[str, Any]) -> dict[str, object]:
    """manifest_create's row attributes: repo_key derived from target_repo, plus the AC count.

    ``target_repo`` and ``repo_key`` are recorded only for a value :func:`workspace.validate_remote`
    accepts, so a rejected one (which may carry a credential) never reaches the toollog.
    """
    try:
        target_repo: str | None = workspace.validate_remote(str(args.get("target_repo") or ""))
    except ValueError:
        target_repo = None
    attrs: dict[str, object] = {"target_repo": target_repo}
    if target_repo:
        attrs["repo_key"] = workspace.repo_name(target_repo)
    try:
        attrs["ac_count"] = len(
            requirements.normalize_inputs(args.get("acceptance_criteria") or [])
        )
    except Exception:  # noqa: BLE001 - attributes are best-effort context
        attrs["ac_count"] = None
    return attrs


@trace("centaur_manifest_create", manifest_arg="task_id", attributes=_create_attributes)
async def centaur_manifest_create(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
    target_repo: Annotated[
        str,
        Field(
            description=(
                "Git clone URL of the one repo this task targets. Required. One of "
                "ssh://[user@]host[:port]/path, user@host:path (the host may be an SSH config "
                "alias), https://host[:port]/path (no credentials in the URL), file:///abs/path, "
                "or an absolute local path. No part may start with '-'. The derived repository "
                "key cannot be '.' or '..'."
            )
        ),
    ],
    target_branch: Annotated[
        str,
        Field(
            default="",
            description=(
                "Base branch the PR targets. Optional; resolved to the repo's default branch by "
                "the first implement/verify/land when omitted. Pinned for the task's life. Must "
                "be a valid branch name (git check-ref-format --branch) not starting with '-'."
            ),
        ),
    ] = "",
    pr_base_repo: Annotated[
        str,
        Field(
            default="",
            description=(
                "Optional override of where land opens the PR (land always pushes the branch to "
                "target_repo). When empty, keep any existing override or infer the parent of a "
                "fork via gh. Supply a clone URL on the same GitHub host to select a different "
                "base repository. Use 'origin' to keep the PR on target_repo."
            ),
        ),
    ] = "",
    description: Annotated[
        str,
        Field(
            default="",
            description=(
                "The change description (the task's requirements prose). Optional; empty "
                "keeps the stored description."
            ),
        ),
    ] = "",
    acceptance_criteria: Annotated[
        list[str | AcceptanceCriterionInput] | None,
        Field(
            default=None,
            description=(
                "The authoritative acceptance criteria, in order: plain strings or "
                "{description} objects; names AC-N are assigned by the tool (an unchanged "
                "description keeps its name, a new one appends the next AC-N). Empty keeps the "
                "stored list. At least one AC is required before plan/implement/verify run."
            ),
        ),
    ] = None,
) -> dict[str, object]:
    """Idempotent upsert of the manifest row, then the requirements row, for this task.

    Returns ``state="new"`` when this call made the manifest and ``state="revised"`` when it
    reattached to an existing one. An abandoned task is refused before any write (use a new task
    id). ``target_repo``, a non-empty ``target_branch`` and a ``pr_base_repo`` other than
    ``'origin'`` are validated (:func:`workspace.validate_remote`,
    :func:`workspace.validate_branch`, :func:`workspace.validate_pr_base_repo`) before any write,
    raising ``ValueError`` naming the field.

    No git, no mirror sync, no worktree (those stay lazy in ``open_work_session``), so ``base_sha``
    stays empty until the first run creates a tree, and ``target_branch`` is never re-pinned. The
    requirements (``description`` + ``acceptance_criteria``) are a SECOND authoritative write after
    the manifest (no combined transaction): a failure there leaves a manifest without requirements,
    which ``@requires(REQUIREMENTS)`` refuses until this tool is re-run. ``@trace`` writes one
    ``toollog`` row. Both state.db writes are authoritative (fatal to this tool on failure).
    """
    settings = load_settings()
    task_id = plans.validate_task_id(task_id)
    target_repo = workspace.validate_remote(target_repo, field="target_repo")
    target_branch = target_branch.strip()
    if target_branch:
        workspace.validate_branch(target_branch)
    pr_base_repo = pr_base_repo.strip()
    if pr_base_repo and pr_base_repo != workspace.PR_BASE_ORIGIN:
        workspace.validate_remote(pr_base_repo, field="pr_base_repo")
        # SSH alias resolution can run a local ssh process.
        await asyncio.to_thread(workspace.validate_pr_base_repo, target_repo, pr_base_repo)
    row, existed = _upsert_manifest(settings, task_id, target_repo, target_branch, pr_base_repo)
    req = _upsert_requirements(settings, task_id, description, acceptance_criteria or [])
    return {
        **_manifest_payload(row),
        "requirements": _requirements_payload(req),
        "state": "revised" if existed else "new",
    }


def _merge_requirements(
    existing: Requirements | None,
    task_id: str,
    description: str,
    criteria: Sequence[str | AcceptanceCriterionInput],
    remove: Sequence[str] = (),
) -> Requirements:
    """Merge the inputs into the ``existing`` requirements row (pure; no I/O).

    A non-empty ``description`` replaces the stored one (empty keeps it); a non-empty AC list
    replaces the stored list, keeping matched names via ``assign_names`` above the stored high-water
    mark (empty keeps it). Then the ``remove`` names are dropped from the result
    (``requirements.drop_criteria``; an unknown name raises). ``max_ac`` carries the high-water
    mark, so a dropped number is never reused.
    """
    stored_ac = existing.acceptance_criteria if existing is not None else []
    floor = existing.high_water if existing is not None else 0
    texts = requirements.normalize_inputs(criteria)
    merged = Requirements(
        task_id=task_id,
        description=description.strip() or (existing.description if existing else ""),
        acceptance_criteria=(
            requirements.assign_names(texts, stored_ac, floor=floor) if texts else stored_ac
        ),
        max_ac=floor,
        created=existing.created if existing is not None else "",
    )
    if not remove:
        return merged
    # Pin the high-water mark BEFORE dropping, so a number assigned by this replace and removed in
    # the same call stays retired too.
    return merged.model_copy(
        update={
            "acceptance_criteria": requirements.drop_criteria(merged.acceptance_criteria, remove),
            "max_ac": merged.high_water,
        }
    )


def _upsert_requirements(
    settings: Settings,
    task_id: str,
    description: str,
    criteria: Sequence[str | AcceptanceCriterionInput],
) -> Requirements | None:
    """Merge the inputs into the stored requirements row and write it; return the result.

    See :func:`_merge_requirements`. Writes only when the merged row has a description or at least
    one AC; else returns the stored row.
    """
    existing = state.get_requirements(settings.state_db, task_id)
    merged = _merge_requirements(existing, task_id, description, criteria)
    if not merged.description and not merged.acceptance_criteria:
        return existing
    return state.put_requirements(settings.state_db, merged)


def _update_attributes(settings: Settings, args: dict[str, Any]) -> dict[str, object]:
    """manifest_update's row attributes: repo_key from the manifest, AC + removal counts."""
    attrs: dict[str, object] = {}
    try:
        task_id = str(args.get("task_id") or "")
        manifest = state.get_manifest(settings.state_db, task_id) if task_id else None
        if manifest is not None:
            attrs["repo_key"] = manifest.repo_key
    except Exception:  # noqa: BLE001 - attributes are best-effort context
        pass
    try:
        criteria = args.get("acceptance_criteria")
        attrs["ac_count"] = (
            len(requirements.normalize_inputs(criteria)) if criteria is not None else None
        )
    except Exception:  # noqa: BLE001 - attributes are best-effort context
        attrs["ac_count"] = None
    try:
        attrs["remove_count"] = len(args.get("remove_acceptance_criteria") or [])
    except Exception:  # noqa: BLE001 - attributes are best-effort context
        attrs["remove_count"] = None
    return attrs


@trace("centaur_manifest_update", manifest_arg="task_id", attributes=_update_attributes)
@requires(Resource.ACTIVE_MANIFEST)
async def centaur_manifest_update(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
    description: Annotated[
        str,
        Field(
            default="",
            description=(
                "The new change description. Optional; empty keeps the stored description."
            ),
        ),
    ] = "",
    acceptance_criteria: Annotated[
        list[str | AcceptanceCriterionInput] | None,
        Field(
            default=None,
            description=(
                "The replacement acceptance criteria, in order: plain strings or {description} "
                "objects. An unchanged description keeps its AC-N name; a new one gets the next "
                "AC-N above every number ever assigned (no renumbering or reuse). Empty keeps the "
                "stored list."
            ),
        ),
    ] = None,
    remove_acceptance_criteria: Annotated[
        list[str] | None,
        Field(
            default=None,
            description=(
                "AC-N names to drop, applied AFTER any acceptance_criteria replacement. An unknown "
                "or malformed name is an error; a dropped number is never reused."
            ),
        ),
    ] = None,
) -> dict[str, object]:
    """Amend an existing task's requirements (description + acceptance criteria).

    Uses the same merge as ``centaur_manifest_create``: a non-empty ``description`` replaces the
    stored one (empty keeps it); a non-empty ``acceptance_criteria`` list replaces the stored list,
    keeping the ``AC-N`` name of each unchanged description and naming new ones above the monotonic
    ``max_ac`` high-water mark; then ``remove_acceptance_criteria`` drops the named criteria
    (numbers are never reused). An update that would leave zero acceptance criteria is rejected.

    Identity is immutable: there is no ``target_repo`` / ``target_branch`` parameter, the manifest
    row is read (to validate it and build the response) but never written, so ``base_sha`` and
    ``target_branch`` cannot change. No git, no mirror sync. The one state.db write — the
    ``requirements`` row — is authoritative (retried; ``StateError`` fails this tool).
    ``@requires(ACTIVE_MANIFEST)`` sits INSIDE ``@trace`` and injects the manifest row, so a
    missing or abandoned manifest fails with a ``status=error`` toollog row. Returns the manifest
    payload plus ``requirements`` and ``state="revised"``.

    Re-plan flow (two steps; this tool never re-plans itself): after updating, call
    ``centaur_plan(task_id, context="<focus hints>")``. An existing plan row puts it in revise
    mode, and the planner reads the amended requirements as its authoritative input (``context``
    is only focus hints, required for revise); with no plan yet it is a normal draft. An approved
    plan keeps its status until revised, so re-approve after the revise.
    """
    settings = load_settings()
    row = current_manifest()
    task_id = row.task_id
    existing = state.get_requirements(settings.state_db, task_id)
    merged = _merge_requirements(
        existing,
        task_id,
        description,
        acceptance_criteria or [],
        remove_acceptance_criteria or [],
    )
    if not merged.acceptance_criteria:
        raise ValueError(
            f"update would leave {task_id} with no acceptance criteria; keep at least one "
            "(plan/implement/verify require at least one AC)"
        )
    req = state.put_requirements(settings.state_db, merged)
    return {
        **_manifest_payload(row),
        "requirements": _requirements_payload(req),
        "state": "revised",
    }


def _requirements_payload(req: Requirements | None) -> dict[str, object] | None:
    return req.model_dump() if req is not None else None


def _upsert_manifest(
    settings: Settings,
    task_id: str,
    target_repo: str,
    target_branch: str,
    pr_base_repo: str = "",
) -> tuple[state.Manifest, bool]:
    """Upsert the manifest row, keeping an existing ``base_sha``/``target_branch`` (never re-pin).

    Returns the stored row and whether a manifest already existed. An abandoned task raises
    :class:`~centaur.state.TaskAbandonedError` before any write (checked ahead of the rebind guard).

    ``manifest_create`` never advances ``base_sha`` and never re-pins ``target_branch`` once set: an
    existing row keeps both; a new call's ``target_branch`` only takes effect when none was stored.
    ``pr_base_repo`` follows :func:`centaur.state.put_manifest`: empty keeps the stored value, a
    non-empty one overwrites it.
    """
    existing = state.get_manifest(settings.state_db, task_id)
    if existing is not None and existing.abandoned:
        raise state.TaskAbandonedError(task_id)
    base_sha = existing.base_sha if existing is not None else ""
    branch = (
        existing.target_branch if existing is not None and existing.target_branch else target_branch
    )
    row = state.put_manifest(
        settings.state_db,
        state.Manifest(
            task_id=task_id,
            target_repo=target_repo,
            target_branch=branch,
            base_sha=base_sha,
            pr_base_repo=pr_base_repo,
        ),
    )
    return row, existing is not None


@trace("centaur_manifest_get", manifest_arg="task_id")
async def centaur_manifest_get(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
) -> dict[str, object]:
    """Return the manifest row, its requirements, the work-state projection, and the rendered plan.

    Reads state.db (the identity, requirements + plan rows) + toollog (the event log the projection
    folds); no lock, no git. A missing manifest is fatal (checked INSIDE the ``@trace`` scope, so it
    records an ``error`` row): a tool cannot report on an unbound task. An abandoned task still
    reads (``work_state.abandoned``). ``requirements`` is the requirements row dump (or ``None``).
    The single-item view surfaces the FULL plan — ``plan_markdown`` (``render_plan`` of the
    ``plan`` row with the requirements, or ``None`` when there is no plan) and ``plan_status``
    (``draft`` | ``approved`` | ``None``) — so the human reads the plan without a file. ``@trace``
    writes one ``toollog`` row.
    """
    settings = load_settings()
    row = require_manifest(settings, task_id)
    work_state = _project(settings, row)
    stored = state.get_plan(settings.state_db, task_id)
    req = state.get_requirements(settings.state_db, task_id)
    return {
        **_manifest_payload(row),
        "requirements": _requirements_payload(req),
        "work_state": work_state.model_dump(),
        "plan_markdown": plans.render_plan(stored, req) if stored is not None else None,
        "plan_status": stored.status if stored is not None else None,
    }


@trace(
    "centaur_manifest_list",
    attributes=lambda _s, a: {
        "repo_key": (a.get("repo_key") or None),
        "state_filter": (a.get("state_filter") or None),
    },
)
async def centaur_manifest_list(
    repo_key: Annotated[
        str,
        Field(
            default="",
            description="Filter to one repo (the repo_name key, e.g. acme__foo); empty = all.",
        ),
    ] = "",
    state_filter: Annotated[
        str,
        Field(
            default="",
            description=(
                "Filter by computed state: new | planned | implemented | verified | landed | "
                "in_flight | abandoned. Empty = no state filter."
            ),
        ),
    ] = "",
) -> dict[str, object]:
    """Enumerate manifests (optionally filtered by repo + computed state), each with its work-state.

    The brittleness fix: in-flight work is discoverable, not remembered. Each item carries the
    manifest row + the projection. ``@trace`` writes one ``toollog`` row (no ``manifest_id``: it
    spans items).
    """
    settings = load_settings()
    wanted_repo = repo_key.strip()
    items: list[dict[str, Any]] = []
    for row in state.list_manifests(settings.state_db):
        if wanted_repo and row.repo_key != wanted_repo:
            continue
        work_state = _project(settings, row)
        if not projection.matches_state_filter(work_state, state_filter):
            continue
        items.append({**_manifest_payload(row), "work_state": work_state.model_dump()})
    return {"manifests": items, "count": len(items)}


def _abandon_attributes(settings: Settings, args: dict[str, Any]) -> dict[str, object]:
    """abandon's row attributes: the repo_key from the (already-required) manifest."""
    task_id = str(args.get("task_id") or "")
    manifest = state.get_manifest(settings.state_db, task_id) if task_id else None
    return {"repo_key": manifest.repo_key} if manifest is not None else {}


@requires(Resource.MANIFEST)
@trace("centaur_manifest_abandon", manifest_arg="task_id", attributes=_abandon_attributes)
@requires(Resource.SESSION_LOCK)
async def centaur_manifest_abandon(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
) -> dict[str, object]:
    """Abandon the task (terminal, authoritative); returns the payload with ``state="abandoned"``.

    Under the task's session lock (``@requires(SESSION_LOCK)``, INSIDE the toollog scope: fails
    with :class:`~centaur.workspace.SessionBusyError` while a run holds it), sets the manifest row's
    ``abandoned_at`` — a fatal state.db write, like the other manifest writes — then removes the
    task's local checkout and its git dir (best-effort). An unsafe storage path stops the
    operation before changing the manifest or deleting anything. Afterwards create / update / plan /
    implement / verify / land refuse the id (use a new task id); get, list and reflect still work.
    Already abandoned: a
    no-op (the injected row says so, and a race to abandon under the lock is covered by
    :func:`centaur.state.abandon_manifest`, which never overwrites the first timestamp). The
    manifest row, the remote branch, any open PR and the mirror ref survive. A missing manifest is
    fatal (``@requires(MANIFEST)`` resolves it BEFORE the scope, so it fails with no row).
    ``@trace`` writes one ``toollog`` row.
    """
    settings = load_settings()
    row = current_manifest()
    if not row.abandoned:
        # Both paths must be safe before making abandonment terminal, including for old rows.
        checkout = workspace.session_worktree_path(
            settings.worktrees_dir, row.repo_key, row.task_id
        )
        git_dir = workspace.session_git_dir(settings.gitdirs_dir, row.repo_key, row.task_id)
        row = state.abandon_manifest(settings.state_db, row.task_id)
        workspace.remove_session_dir(checkout)
        workspace.remove_session_dir(git_dir)
    return {**_manifest_payload(row), "state": "abandoned"}


def _project(settings: Settings, row: state.Manifest) -> projection.WorkState:
    """Compute the work-state projection for a manifest row (toollog log + plan approval)."""
    return projection.project_for_task(settings, row.task_id)


def _manifest_payload(row: state.Manifest) -> dict[str, object]:
    """The manifest row as a serialisable dict, including the DERIVED ``repo_key`` / ``branch``."""
    return {
        "task_id": row.task_id,
        "target_repo": row.target_repo,
        "target_branch": row.target_branch,
        "base_sha": row.base_sha,
        "pr_base_repo": row.pr_base_repo,
        "abandoned_at": row.abandoned_at,
        "repo_key": row.repo_key,
        "branch": row.branch,
        "created": row.created,
        "modified": row.modified,
    }
