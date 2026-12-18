"""The ``centaur_land`` flow: commit, push, open the PR, record, and tear the work session down.

land is the **sole pusher** in the system (see the work-session guardrails in AGENTS.md): implement
and verify never push. On the work session the tool's ``@requires(WORK_SESSION)`` opened for a
task (reuse-or-reconstruct, under the task's session lock), it commits any outstanding change with
the plan-derived title, pushes the (deterministic, task-named) branch, opens (or updates) the PR,
records the result in its toollog row (the ``base_sha`` in attributes; the
``pushed_sha``/``pull_request_url`` in the result — these are DERIVED facts, never stored on the
manifest), and removes the LOCAL session. The pushed branch lives on the remote; the durable
``state.db`` manifest row (identity + ``base_sha``) survives too.

The push is a **session → mirror → origin handoff** (:func:`workspace.push_session_branch`): the
session clone's own remote is only the mirror (with a non-functional push URL), so the parent
fetches the scrubbed session branch into a private ``refs/centaur/sessions/<branch>`` ref of the
mirror and pushes its exact commit after checking it against the post-commit task HEAD.
The PR is likewise opened from the mirror with an explicit ``--head``. A changed branch, commit
or dirty worktree after the push keeps the local session available for recovery.

**Fork -> upstream PR, by inference.** Before the push to the fork ``origin``, land resolves
the PR target once (:func:`workspace.resolve_pr_target`, reused for the create and the
already-exists lookup): when ``gh repo view <target_repo> --json isFork,parent`` reports a fork,
the PR is opened against the parent with ``--repo <HOST/OWNER/REPO>`` and a cross-fork
``--head <fork-owner>:<branch>``. A non-fork or failed probe targets origin. A same-host
``pr_base_repo`` selects that base repository, while ``origin`` keeps the PR on the fork.
The base branch is the manifest's pinned
``target_branch`` (``open_work_session`` always pins it — the fork's default branch name unless the
creator pinned one); only an unpinned manifest falls back to the parent's default branch
(:func:`workspace.remote_default_branch`) against a parent, else the mirror's default branch.

Opening the PR is **idempotent**: a follow-up land after a PR review fix re-pushes the same branch,
for which a PR is already open — :func:`workspace.open_pull_request` treats that as success and
returns the existing PR's URL rather than raising, so the push updates the PR and the session is
still torn down. (A raise there would skip teardown and leak the local worktree/branch/lock.)

verify is **not** a prerequisite: a user can land without running verify. The latest verify verdict
is a PROJECTION read back from the toollog event log (``centaur_verify``'s recorded result); if
present it is surfaced in the PR body for the human, but a missing or failing verdict never blocks
landing (the operator/harness decides — like plan's human gate).

This is a parent-side flow: no model turn runs. Its record is the ``centaur_land`` toollog row the
tool writes (no turnlog rows).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from centaur import plans, state, toollog, workspace
from centaur.agents.verify.types import VerifyResult
from centaur.config import Settings

# Marks a PR as centaur-authored. An HTML comment (invisible in rendered Markdown) wrapping a JSON
# object, so downstream tooling can detect + parse it. JSON (not a bare sentinel) so more fields can
# be added later without changing the fences readers key off.
_MARKER_BEGIN = "<!-- centaur:authorship"
_MARKER_END = "-->"


class LandError(RuntimeError):
    """A fatal error in the land flow (e.g. nothing to land)."""


@dataclass
class LandInputs:
    target_repo: str
    task_id: str


@dataclass
class LandResultOut:
    status: str  # "ok" | "error"
    task_id: str
    branch: str = ""
    pull_request_url: str = ""
    committed: bool = False
    verify_verdict: str = ""
    # The session's fixed base and the pushed head, captured before the manifest is torn down.
    base_sha: str = ""
    pushed_sha: str = ""


@dataclass
class LandDeps:
    settings: Settings


async def run_land(
    inputs: LandInputs, session: workspace.WorkSession, deps: LandDeps
) -> LandResultOut:
    """Commit (if needed), push, open/refresh the PR, record, and remove the local session.

    ``session`` is opened by the tool's ``@requires(WORK_SESSION)`` under the task's session lock
    (held for this whole flow); land never opens one itself, but it does remove the local
    checkout on success.
    """
    try:
        result = await _land(deps, inputs, session)
        _record(result.base_sha)
        return result
    except Exception:
        _record(session.manifest.base_sha)
        raise


async def _land(
    deps: LandDeps, inputs: LandInputs, session: workspace.WorkSession
) -> LandResultOut:
    stored = _load_plan(deps, inputs)
    title = _pr_title(inputs, stored)

    # Enforce the host binding on stored overrides before changing the checkout or the remote.
    manifest = session.manifest
    identity = session.identity
    target = await asyncio.to_thread(
        workspace.resolve_pr_target,
        manifest.target_repo,
        override=manifest.pr_base_repo,
        identity=identity,
    )

    # Commit any outstanding change (implement may already have committed; a no-op is fine).
    # Every commit, push and gh call below runs as the task's identity (the target_repo's profile,
    # also against a fork's parent).
    committed = await asyncio.to_thread(
        workspace.commit_all_if_changed, session.worktree, title, identity=identity
    )

    # Nothing to land if the branch has no commits beyond the base and nothing was committed now.
    base_sha = session.manifest.base_sha
    head_sha = await asyncio.to_thread(workspace.session_head_sha, session.worktree)
    if not committed and head_sha == base_sha:
        raise LandError(
            f"nothing to land for {inputs.task_id}: the work session has no committed change "
            f"(run centaur_implement first)"
        )

    # The branch is deterministic (the task id), so there is nothing to rename: a follow-up land
    # re-pushes the SAME branch, keeping one PR per task. The nice, plan-derived name lives in
    # the PR title, not the branch.
    worktree = session.worktree
    await asyncio.to_thread(
        workspace.push_session_branch,
        worktree,
        expected_sha=head_sha,
        locks_dir=deps.settings.state_dir / "locks",
        identity=identity,
    )
    # The PR base is the manifest's pinned target_branch (open_work_session always pins one). Only
    # an unpinned manifest falls back: to the parent's default branch when the PR targets a parent,
    # else to the fork origin mirror's default.
    base = manifest.target_branch or (
        await asyncio.to_thread(
            workspace.remote_default_branch, target.parent_remote, identity=identity
        )
        if target.repo
        else await asyncio.to_thread(workspace.default_branch, worktree.mirror)
    )
    # The latest verify verdict is a PROJECTION over the toollog event log (not a stored manifest
    # field): surface it in the PR body for the human, but it never gates landing.
    verify = _latest_verify(deps, inputs.task_id)
    body = _pr_body(inputs, verify, stored)
    url = await asyncio.to_thread(
        workspace.open_pull_request,
        worktree.mirror,
        head=worktree.branch,
        title=title,
        body=body,
        base=base,
        target=target,
        identity=identity,
    )

    verdict = verify.verdict if verify is not None else ""

    # Remove the LOCAL session (pushed branch + durable manifest row survive). The PR url / pushed
    # sha are DERIVED facts carried in this tool's toollog result, not stored on the manifest.
    await asyncio.to_thread(_remove_landed_session, session, head_sha)
    return LandResultOut(
        status="ok",
        task_id=inputs.task_id,
        branch=worktree.branch,
        pull_request_url=url,
        committed=committed,
        verify_verdict=verdict,
        base_sha=base_sha,
        pushed_sha=head_sha,
    )


def _remove_landed_session(session: workspace.WorkSession, pushed_sha: str) -> None:
    """Keep work an operator or IDE added while the push or PR was in flight."""
    worktree = session.worktree
    try:
        changed = (
            workspace.worktree_has_changes(worktree)
            or workspace.session_head_sha(worktree) != pushed_sha
        )
    except workspace.GitError as exc:
        raise LandError(
            f"Pushed {pushed_sha} but could not verify the session. Kept locally."
        ) from exc
    if changed:
        raise LandError(f"Pushed {pushed_sha} but the session changed. Kept locally.")
    workspace.remove_work_session(session)


def _latest_verify(deps: LandDeps, task_id: str) -> VerifyResult | None:
    """The latest ok verify verdict for the task, read back from the toollog event log.

    The verdict is a projection, not a stored manifest field: verify records the full typed
    :class:`VerifyResult` in its toollog ``result['verify_result']``, and land reads the latest one.
    Best-effort — a missing/invalid verdict surfaces nothing in the PR body (never gates landing).
    """
    rows = toollog.tool_rows_for_manifest(
        deps.settings.toollog_db,
        task_id,
        retention_days=deps.settings.toollog.message_retention_days,
    )
    latest: dict[str, Any] | None = None
    for row in rows:
        if row.get("tool") == "centaur_verify" and row.get("status") == "ok":
            latest = row
    if latest is None:
        return None
    result = latest.get("result")
    data = result.get("verify_result") if isinstance(result, dict) else None
    if not isinstance(data, dict):
        return None
    try:
        return VerifyResult.model_validate(data)
    except ValueError:
        return None


def _load_plan(deps: LandDeps, inputs: LandInputs) -> plans.StoredPlan | None:
    """Load the plan for the PR title/body from the ``state.db`` plan row (None when absent).

    Best-effort: the plan is the ``plan`` row keyed by the task (the canonical store; no plan
    files).
    """
    return state.get_plan(deps.settings.state_db, inputs.task_id)


def _pr_title(inputs: LandInputs, stored: plans.StoredPlan | None) -> str:
    if stored is not None:
        return stored.pr_title
    # No plan row: the (deterministic) branch name titles the PR and the catch-up commit.
    return plans.branch_name(inputs.task_id)


def _pr_body(
    inputs: LandInputs, verify: VerifyResult | None, stored: plans.StoredPlan | None
) -> str:
    """Render the PR body as a sequence of Markdown sections, joined by blank lines.

    Sections are composed independently and ``"\n\n".join``-ed so every heading is followed by a
    blank line before its body — Markdown renders a heading cramped against its content otherwise.
    The authorship marker is always the final section (downstream tooling parses it).
    """
    summary = (
        stored.content.executive_summary.strip()
        if stored is not None and stored.content.executive_summary.strip()
        else "Automated implementation by centaur."
    )
    details = f"- **Target repo:** `{inputs.target_repo}`"
    sections = [_section("Summary", summary), _section("Details", details)]
    if stored is not None:
        sections.append(_section("Tests", _tests_section(stored.content)))
    if verify is not None:
        sections.append(_section("Verification", _verify_summary(verify)))
    sections.append(_authorship_marker())
    return "\n\n".join(sections) + "\n"


def _section(heading: str, body: str) -> str:
    """A Markdown section: an ``###`` (H3) heading, a blank line, then the body.

    H3 keeps PR headings compact — GitHub renders H2 (``##``) with a heavy underline rule that looks
    oversized for a PR description. Sub-labels inside a section stay bold text, not headings.
    """
    return f"### {heading}\n\n{body}"


def _tests_section(content: plans.PlanContent) -> str:
    """The Tests section body, rendered from the plan's TDD fields."""
    if not content.tests_required:
        return "_No automated tests required for this change._"
    items = [item.strip() for item in content.test_plan if item.strip()]
    if items:
        bullets = "\n".join(f"- {item}" for item in items)
        return f"Behaviours covered by tests:\n\n{bullets}"
    return "Tests were written following the plan's TDD approach."


def _authorship_marker() -> str:
    """An HTML-comment authorship marker wrapping a JSON payload, appended to the PR body.

    Invisible in rendered Markdown but machine-parseable, so downstream tooling can detect a
    centaur-authored PR. JSON (not a bare sentinel) so more fields can be added over time; a reader
    locates the block by the ``_MARKER_BEGIN``/``_MARKER_END`` fences and JSON-parses between them.
    """
    data: dict[str, Any] = {"authored_by": "centaur"}
    return f"{_MARKER_BEGIN} {json.dumps(data, separators=(',', ':'))} {_MARKER_END}"


def _verify_summary(verify: VerifyResult) -> str:
    """A short human-readable block from the most recent verify verdict, for the PR body."""
    verdict = "PASS" if verify.passed else "FAIL"
    parts = [f"**Verdict:** {verdict} — {verify.summary.strip()}"]
    if verify.criteria_met:
        bullets = "\n".join(
            f"- [{'x' if c.met else ' '}] {c.criterion.name}: {c.criterion.description}"
            for c in verify.criteria_met
        )
        parts.append(f"**Acceptance criteria**\n\n{bullets}")
    if verify.checks:
        bullets = "\n".join(
            f"- `{c.command}`: {'pass' if c.passed else 'FAIL'}" for c in verify.checks
        )
        parts.append(f"**Checks**\n\n{bullets}")
    return "\n\n".join(parts)


def _record(base_sha: str) -> None:
    """Add the session's ``base_sha`` to the enclosing ``centaur_land`` tool call. Never raises.

    Land runs no agent turn, so its record is the tool's one toollog row: the tool stores the
    ``pushed_sha``/``pull_request_url`` in its ``result``, and this keeps the ``base_sha`` in its
    attributes — that row is the durable record reflect / the work-state projection read the PR
    outcome from. An error row still carries the attached session's ``base_sha``.
    """
    try:
        call = toollog.current_tool_call()
        if call is not None and base_sha:
            call.attributes["base_sha"] = base_sha
    except Exception:  # noqa: BLE001 - telemetry is best-effort; never fail the turn over it
        pass
