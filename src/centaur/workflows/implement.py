"""The ``centaur_implement`` graph: bind session, warmup, (TDD) write_tests, implement, review.

A run is strictly plan-driven: it requires an APPROVED ``plan`` row (enforced in the tool), so
there is no ``compose`` model turn — the typed :class:`~centaur.plans.PlanContent` is consumed
directly. ``make_session`` pulls slug/role/title and the ``tests_required`` decision off the
approved plan.

implement operates on the **work session** for ``(task_id, repo)``: a persistent, reusable
checkout shared with ``centaur_verify`` / ``centaur_land`` (see AGENTS.md), opened by the tool's
``@requires(WORK_SESSION)`` under the task's session lock and passed in on the state. It is
**mode-less** — "respond to PR comments" is the harness's job (it feeds comment text in as
``context``); there is no follow-up mode here. implement **never pushes and never opens a PR** (that
is ``land``'s sole job): it ends with the change in the work session, committing locally so the
session carries committed state, and caches the repo guide in state.db's ``repo_guide`` table so a
later ``verify`` runs the repo's own checks and both agents stay oriented.

``warmup`` splits the node's two concerns by lifetime. The **knowledge** it derives is a terse
:class:`RepoGuide` of build/test/CI entry points (several path-scoped targets: unit vs. integration,
a compile step, a monorepo's multiple stacks, so later agents run only what a change touches). That
guide is repo-stable and cacheable across tasks. The **env warming** it does as a side effect
(running the key setup/build commands against the writable worktree so the implementer gets resolved
deps) is per-worktree and ephemeral, never cacheable across checkouts. Warming is ALWAYS-ON (the
node always runs a turn, except the same-session skip); the holistic discovery is the CONDITIONAL
part. It is **proceed-soft** (an empty guide is recorded, not fatal). The guide is cached in
``state.db``'s ``repo_guide`` table (keyed by repo). The node resolves four cases, in order:

1. ``rediscover=True``: run a FULL discover+warm; overwrite the repo_guide cache.
2. else the session was REUSED in place and the repo's guide is already cached: skip the turn
   entirely (env already warm on disk, guide known); no row is written for the skip — the next
   turn that runs carries ``warmup_skipped: true`` in its turnlog attributes.
3. else a repo-cache HIT (cached guide for this repo) on a non-reused session: inject the cached
   guide and run a WARMUP-ONLY turn (warm the cold worktree from the guide; do NOT re-explore).
   Recorded as a normal turn (it runs an agent).
4. else (no cache): run a FULL discover+warm, then write the repo_guide cache.

The repo-guide cache is the task-independent ``repo_guide`` table in ``state.db``
(:mod:`centaur.state`), keyed by ``repo_key``, so there is ONE guide per repo that both implement
and ``verify`` read. It survives across tasks and across session reconstruction.
Only a NON-EMPTY guide is cached, so a transient/empty discovery self-heals on the next full run
rather than being pinned. The ``[implement].discover_cache`` toggle turns the cache off entirely
(always full discovery, never read/write); ``rediscover`` is the per-run override that forces a full
discovery even when the cache is enabled.

Topology is declared in one place in :func:`build_implement_graph`::

    start -> make_session -> warmup -> tdd_gate
                                           │
          ┌──────────────── tdd_gate (tests_required?) ─────────────┐
          v (yes)                                              v (no)
      write_tests ──────────────> implement <───────────────────┘
                                       │
                                       v
                                    review -> review_outcome ─┐
                                       ^   (changes, <max)      │
                                       └── back to tdd_gate ────┘
                                                      │ (approve | max loops)
                                                      v
                                                   finalize -> End

``tdd_gate`` is the TDD block's single entrypoint (a "superstate"): on first entry AND on every
review re-entry it re-decides ``tests_required`` (from the plan), so when tests are required the
re-work loop runs ``write_tests`` (seeing the review feedback) BEFORE ``implement``.

The coder turns (warmup/write_tests/implement) run against the WRITABLE session checkout. Git
credentials stay in the parent, which commits locally at ``finalize`` and never pushes. The
parent owns every commit: the session's git dir is parent-owned and granted to every turn
read-only, with a private copy of the index in the turn's scratch (``GIT_INDEX_FILE``), so a turn
can inspect history and roll files back but cannot commit, stash, reset or change branches. The
change is committed at ``finalize`` as the host (author, committer and signature).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, cast

from pydantic_graph import Graph, GraphBuilder

from centaur import plans, state, toollog, workspace
from centaur.agents.implement.types import (
    ImplementResult,
    RepoGuide,
    ReviewResult,
    WriteTestsResult,
)
from centaur.config import AgentName, Settings
from centaur.plans import PlanContent
from centaur.requirements import Requirements, render_requirements_prompt
from centaur.sandbox import AgentTurn, AgentTurnResult, AgentTurnRunner, SandboxError
from centaur.sandbox.buildenv import BuildEnv, prepare_build_env
from centaur.sandbox.host import host_profile
from centaur.workflows.plan import (
    context_repos_payload,
    create_context_checkouts,
    remove_context_checkouts,
)

_IMPL_CHILD = "centaur.agents.implement.child"


@dataclass
class ImplementState:
    """Inputs plus everything the nodes build during one implement call."""

    target_repo: str
    task_id: str
    context: str = ""
    # The approved, typed plan this run implements (loaded + gated in the tool).
    plan: PlanContent | None = None
    # The task's authoritative requirements (description + typed AC), loaded once by the tool;
    # the definition of done, rendered as a parent-side snapshot into each coder/review payload.
    requirements: Requirements | None = None
    target_branch: str = ""
    # Force a fresh FULL discovery+warm even when a cached repo guide exists, overwriting the cache
    # (the per-run override for the cross-task repo-guide cache). See the module docstring.
    rediscover: bool = False
    # The work session the tool's @requires(WORK_SESSION) opened (under the session lock).
    session: workspace.WorkSession | None = None
    # Built during the run.
    repo_guide: RepoGuide | None = None
    wrote_tests: WriteTestsResult | None = None
    last_implement: ImplementResult | None = None
    review: ReviewResult | None = None
    review_loops: int = 0
    # Set when warmup was skipped (the reason); carried onto the NEXT turn that runs, then cleared.
    warmup_skip_reason: str = ""
    unresolved_findings: list[dict[str, Any]] = field(default_factory=list)
    slug: str = "change"


@dataclass
class ImplementResultOut:
    """What the tool returns to the caller."""

    status: str  # "ok" | "error"
    task_id: str
    branch: str = ""
    tests_passed: bool = False
    review_verdict: str = ""
    unresolved_findings: int = 0
    committed: bool = False


@dataclass
class ImplementDeps:
    settings: Settings
    # The runner for the writable coder turns, built from the [sandbox.implement] policy (separate
    # from the planner's runner).
    runner: AgentTurnRunner | None = None


class ImplCtx(Protocol):
    """The slice of the graph context the nodes and helpers use (StepContext / GraphRunContext)."""

    @property
    def state(self) -> ImplementState: ...
    @property
    def deps(self) -> ImplementDeps: ...


# ---------------------------------------------------------------------------------------
# Running one sandboxed implement turn + recording it. Shared by every coder/review stage.
# ---------------------------------------------------------------------------------------


async def _run_stage(
    ctx: ImplCtx,
    *,
    stage: str,
    payload_extra: dict[str, Any],
    read_only: bool,
    extra_read_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Run one implement child turn for ``stage`` over the session checkout; return its result.

    Records a turnlog row. The worktree is mounted read-only (review) or read-write (warmup/
    write_tests/implement); ``extra_read_roots`` (the discoverer's context-repo checkouts) are
    mounted read-only beside it. Raises :class:`SandboxError` if the turn fails.
    """
    settings = ctx.deps.settings
    obs = settings.observability
    runner = ctx.deps.runner
    session = ctx.state.session
    assert session is not None  # supplied by the tool, checked by make_session
    if runner is None:
        raise SandboxError("no sandbox runner is available for an implement turn")

    # The stage string IS the agent role name (discoverer/test_author/implementer/reviewer), so each
    # stage resolves its own full per-turn config (model + reasoning + budgets) through the nested
    # [implement.<role>] sub-table over [implement.defaults].
    agent = cast("AgentName", f"implement.{stage}")
    rc = settings.resolved_model_config(agent)
    model_id = rc.model
    # The model descriptor (payload) + endpoint/key (child env); the child builds the model and
    # resolves its window/output budget from pydantic-ai.
    mt = settings.model_turn(agent)
    budget = settings.turn_budget(agent, mt)

    worktree = session.worktree
    build = prepare_build_env(settings, worktree.path, session.manifest.repo_key)
    turn = AgentTurn(
        module=_IMPL_CHILD,
        model_base_url=mt.base_url,
        model_api_key=mt.api_key,
        # The session git dir is read-only to every turn: never a write root.
        read_roots=(worktree.path, *_git_dir_root(worktree), *extra_read_roots),
        write_roots=() if read_only else (worktree.path,),
        target_worktree=worktree.path,
        otlp_endpoint=settings.phoenix_endpoint if obs.enabled else None,
        otlp_port=obs.port if obs.enabled else None,
        otlp_project=obs.project_name,
        **budget.turn_kwargs,
        deps_root=build.deps_root,
        java_home=build.java_home,
        maven_build=build.maven_build,
        host_maven_settings=build.host_maven_settings,
        host_configs=build.host_configs,
        package_indexes=build.package_indexes,
    )
    sandbox_protocol = runner.policy.describe(
        derived_hosts=settings.model_hosts,
        deps_root=build.deps_root,
        java_home=build.java_home,
        buildenv=settings.buildenv,
    )
    payload: dict[str, Any] = {
        "stage": stage,
        "task_id": ctx.state.task_id,
        "target_repo": ctx.state.target_repo,
        "sandbox_protocol": sandbox_protocol,
        "model": budget.model_block,
        **payload_extra,
    }

    scratch_root = settings.state_dir / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"centaur-impl-{stage}-", dir=scratch_root))
    timer = toollog.TurnTimer()
    try:
        # The turn's private index copy, discarded with scratch; the parent's index is untouched.
        index = await asyncio.to_thread(workspace.copy_session_index, worktree, scratch)
        turn = replace(turn, git_index_file=index)
        result = await asyncio.to_thread(runner.run, turn, payload, scratch=scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    status = "ok" if (result.ok and result.result is not None) else "error"
    _record(
        ctx,
        stage=stage,
        model_id=model_id,
        result=result,
        timer=timer,
        status=status,
        build=build,
    )
    if status == "error":
        detail = result.stderr.strip() or f"exit code {result.exit_code}"
        raise SandboxError(f"implement turn ({stage}) failed: {detail}")
    data = dict(result.result or {})
    data.pop("_trace_id", None)
    return data


def _record(
    ctx: ImplCtx,
    *,
    stage: str,
    model_id: str,
    result: AgentTurnResult,
    timer: toollog.TurnTimer,
    status: str,
    build: BuildEnv | None = None,
) -> None:
    """Record one implement turn as a turnlog row (+ its messagelog rows). Never raises.

    ``model_id`` is the stage's resolved model (per the nested [implement.<stage>] config). A
    skipped warmup has no row of its own: the first turn after it carries ``warmup_skipped: true``
    (and the ``skip_reason``) instead.
    """
    skip_reason, ctx.state.warmup_skip_reason = ctx.state.warmup_skip_reason, ""
    settings = ctx.deps.settings
    metrics = result.metrics or {}
    runner = ctx.deps.runner

    def identity() -> dict[str, Any]:
        return {
            "task_id": ctx.state.task_id or None,
            "target_repo": ctx.state.target_repo or None,
            "repo_key": _repo_key(ctx),
        }

    try:
        call = toollog.current_tool_call()
        if call is not None:
            call.attributes.update({k: v for k, v in identity().items() if v})
    except Exception:  # noqa: BLE001 - telemetry is best-effort; never fail the turn over it
        pass
    toollog.record_turn_safe(
        settings.toollog_db,
        status=status,
        model=model_id,
        metrics=metrics,
        duration_ms=timer.elapsed_ms(),
        sandbox=lambda: (
            toollog.sandbox_attributes(
                runner.policy,
                derived_hosts=settings.model_hosts,
                deps_root=build.deps_root if build else None,
                java_home=build.java_home if build else None,
                maven_settings=bool(build and build.maven_build),
                host_config_reused=build.host_config_reused if build else (),
                host=host_profile(),
            )
            if runner is not None
            else None
        ),
        attributes=lambda: {
            "stage": stage,
            **identity(),
            "model_id": model_id,
            "review_loop": ctx.state.review_loops or None,
            "warmup_skipped": bool(skip_reason),
            "skip_reason": skip_reason or None,
            "exit_code": result.exit_code,
            "diagnostics": result.diagnostics,
        },
        retention_days=settings.toollog.message_retention_days,
    )


def _git_dir_root(worktree: workspace.Worktree) -> tuple[Path, ...]:
    """The session's parent-owned git dir as a (read-only) root, when it has one."""
    return (worktree.git_dir,) if worktree.git_dir is not None else ()


def _repo_key(ctx: ImplCtx) -> str | None:
    """The normalized repo key for turnlog rows (``None`` without a target repo)."""
    return workspace.repo_name(ctx.state.target_repo) if ctx.state.target_repo else None


# ---------------------------------------------------------------------------------------
# Node bodies. Topology is wired in build_implement_graph.
# ---------------------------------------------------------------------------------------


async def _make_session(ctx: ImplCtx) -> PlanContent:
    """Bind the run to the work session the tool supplied (parent-side; no model).

    The session (reuse-or-reconstruct, shared with verify/land) is opened by the tool's
    ``@requires(WORK_SESSION)`` under the task's session lock and handed in on the state; this node
    never opens one. It derives the slug from the plan title (so the PR title reads nicely) and
    adopts the session's pinned ``target_branch``. Returns the typed plan the next nodes consume.
    """
    plan = ctx.state.plan
    assert plan is not None  # the tool requires an approved plan
    session = ctx.state.session
    if session is None:
        raise ValueError(
            "the implement graph needs a work session on its state (the tool opens it with "
            "@requires(WORK_SESSION))"
        )
    ctx.state.slug = plans.slugify(plan.title or ctx.state.task_id)
    ctx.state.target_branch = session.manifest.target_branch or ctx.state.target_branch
    return plan


# A per-session marker (parent-only, inside the checkout's ``.git`` so it is never tracked, never
# pushed, and is removed with the session) recording that a warmup/discover turn COMPLETED on this
# checkout. Its presence is what lets a later reuse take the cheap no-warmup skip; its absence (a
# warmup that raised before finishing) forces a real re-warm instead of trusting a half-built env.
def _warmup_marker_path(settings: Settings, session: workspace.WorkSession) -> Path:
    """The warmup-success marker path — PARENT-ONLY, never inside the child-writable checkout.

    The session ``.git`` (and the whole checkout) is untrusted input the parent must not write
    through (see AGENTS.md): a child turn could symlink a marker placed there to a host file and the
    unsandboxed parent write would follow it. So the marker lives under the state dir
    (``<state>/warmup/<repo_key>__<task>``), outside every sandbox write root and outside the
    checkout, keyed by the session identity. It is created without following symlinks.

    The marker outlives ``remove_work_session`` (it is parent-only, not under the checkout), so it
    is bound to the checkout GENERATION explicitly: :func:`_clear_warmup_marker` drops any stale
    marker whenever a session is NOT reused (freshly created or reconstructed), so a marker from a
    prior landed generation can never let a fresh, not-yet-warmed checkout skip setup.
    """
    name = f"{session.manifest.repo_key}__{session.manifest.task_id}"
    return settings.state_dir / "warmup" / name


def _clear_warmup_marker(settings: Settings, session: workspace.WorkSession) -> None:
    """Drop any existing warmup marker for a NEW checkout generation. Best-effort; never raises.

    Called when a session is not reused (created or reconstructed): the marker survives teardown, so
    without this a marker written by a prior landed generation would be read by the new checkout
    (``reused=True`` on its NEXT run) and wrongly skip setup even though this generation was never
    warmed. Clearing it binds the marker to the current generation.
    """
    try:
        _warmup_marker_path(settings, session).unlink()
    except (OSError, FileNotFoundError):
        pass


def _warmup_succeeded(settings: Settings, session: workspace.WorkSession) -> bool:
    """Whether a prior warmup/discover turn completed for this session (False on any error)."""
    try:
        return _warmup_marker_path(settings, session).is_file()
    except OSError:
        return False


def _mark_warmup_succeeded(settings: Settings, session: workspace.WorkSession) -> None:
    """Record that a warmup/discover turn completed for this session. Best-effort; never raises.

    Writes the parent-only marker with ``O_NOFOLLOW`` so the write never follows a symlink. The dir
    is parent-owned, so a planted symlink there is not a concern, but ``O_NOFOLLOW`` is cheap
    defense-in-depth.
    """
    try:
        path = _warmup_marker_path(settings, session)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Drop a pre-existing marker (or symlink) first, then create fresh with O_NOFOLLOW so the
        # write can never traverse a link.
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_TRUNC, 0o600)
        try:
            os.write(fd, b"ok\n")
        finally:
            os.close(fd)
    except OSError:
        # The marker is an optimization (it only enables the cheap reuse skip); a write failure just
        # means the next run re-warms, which is safe. Never fail the run over it.
        pass


async def _warmup(ctx: ImplCtx) -> RepoGuide:
    """Warm the session checkout and resolve its ``RepoGuide`` (knowledge + env, split by lifetime).

    The node always leaves the implementer a warm env (deps resolved, key build run) AND a known
    repo guide. Warming is always-on (an agent turn runs over the WRITABLE checkout); the holistic
    discovery is the conditional part. Proceed-soft: an empty guide is recorded, never fatal (a docs
    change needs no verified check). Four cases, in order (see the module docstring):

    1. ``rediscover`` forces a FULL discover+warm, overwriting the repo_guide cache.
    2. A REUSED session on a repo whose guide is already cached is the cheap skip: the env a prior
       run built is on disk and the guide is known, so re-running would only re-derive the same
       guide against the same tree. No turn runs; the next turn that does carries
       ``warmup_skipped`` (``skip_reason=session_reused``).
    3. A repo-cache HIT on a non-reused session injects the cached guide and runs a WARMUP-ONLY turn
       (warm the cold worktree from the guide; do not re-explore).
    4. Otherwise a FULL discover+warm, caching the (non-empty) result for a later task.

    The guide is read from / written to the task-independent ``repo_guide`` table in state.db
    (keyed by ``repo_key``). verify reads the same table.
    """
    settings = ctx.deps.settings
    session = ctx.state.session
    assert session is not None
    repo_key = session.manifest.repo_key
    # A not-reused session is a NEW checkout generation (freshly created or reconstructed from the
    # remote). The warmup marker is parent-only and outlives teardown, so drop any marker a prior
    # landed generation left before this run can warm (or fail to warm) the new tree — otherwise the
    # stale marker would let this generation's NEXT run (reused=True) skip setup unwarmed.
    if not session.reused:
        _clear_warmup_marker(settings, session)
    cache_enabled = settings.implement.discover_cache
    cached = (
        state.get_repo_guide(settings.state_db, repo_key)
        if (not ctx.state.rediscover and cache_enabled)
        else None
    )

    # Case 2: same-session reuse with a known guide AND a prior warmup that actually COMPLETED on
    # this checkout. The cheap skip assumes the env a prior run built is on disk, but a reused
    # session only proves the CHECKOUT survived, not that warmup finished installing deps (a warmup
    # that raised still leaves the tree). The repo guide is a per-repo cache, so its presence does
    # not imply this session was warmed. So gate the skip on a per-session warmup-success marker;
    # without it, fall through and warm the worktree for real.
    if (
        not ctx.state.rediscover
        and session.reused
        and cached is not None
        and _warmup_succeeded(settings, session)
    ):
        ctx.state.repo_guide = cached
        ctx.state.warmup_skip_reason = "session_reused"
        return cached

    # Case 3: a cached repo guide (cross-task) on a cold (or unconfirmed) worktree -> warmup
    # only. Also the reuse-without-a-success-marker fall-through: re-warm rather than trust an
    # unconfirmed env.
    if cached is not None and cached.targets:
        guide = await _warmup_only(ctx, cached)
    else:
        # Case 1 (rediscover) and case 4 (no cache): FULL discover+warm.
        guide = await _full_discover(ctx)
        # Cache only a NON-EMPTY guide, so a transient/empty discovery self-heals next run instead
        # of being pinned. Honour the toggle (never write when disabled).
        if cache_enabled and guide.targets:
            await asyncio.to_thread(state.put_repo_guide, settings.state_db, repo_key, guide)

    # A warm/discover turn returned without raising, so the env is built on THIS checkout: record
    # the per-session success marker so a later reuse can take the cheap skip (case 2).
    _mark_warmup_succeeded(settings, session)
    ctx.state.repo_guide = guide
    return guide


async def _full_discover(ctx: ImplCtx) -> RepoGuide:
    """Run a FULL discover+warm turn (explore the repo AND warm the worktree); return its guide.

    The optional ``context_repos`` are shallow read-only checkouts mounted for this turn only (a
    failed clone is skipped with a warning) and removed once it ends.
    """
    summary = ctx.state.plan.executive_summary if ctx.state.plan else ctx.state.context
    checkouts = await asyncio.to_thread(create_context_checkouts, ctx.deps.settings)
    try:
        data = await _run_stage(
            ctx,
            stage="discoverer",
            payload_extra={
                "warmup_only": False,
                "plan_summary": summary,
                "context_repos": context_repos_payload(checkouts),
            },
            read_only=False,
            extra_read_roots=tuple(tree.path for _, tree in checkouts),
        )
    finally:
        await asyncio.to_thread(remove_context_checkouts, checkouts)
    return RepoGuide.model_validate(data)


async def _warmup_only(ctx: ImplCtx, cached_guide: RepoGuide) -> RepoGuide:
    """Run a WARMUP-ONLY turn: inject the cached guide, warm the cold worktree, do not re-explore.

    The agent echoes the injected guide back (possibly with updated ``notes``), so the node's
    ``RepoGuide.model_validate`` is unchanged. A sandboxed turn by design: warming runs the repo's
    own setup commands, which must never shell out from the unsandboxed parent (see AGENTS.md).
    """
    data = await _run_stage(
        ctx,
        stage="discoverer",
        payload_extra={
            "warmup_only": True,
            "repo_guide": cached_guide.model_dump(),
        },
        read_only=False,
    )
    return RepoGuide.model_validate(data)


@dataclass(frozen=True)
class _WriteTests: ...


@dataclass(frozen=True)
class _SkipTests: ...


async def _tdd_gate(ctx: ImplCtx) -> _WriteTests | _SkipTests:
    """The TDD block's single entrypoint: route on whether the plan requires tests."""
    plan = ctx.state.plan
    if plan is not None and plan.tests_required:
        return _WriteTests()
    return _SkipTests()


def _primary_test_command(ctx: ImplCtx) -> str:
    """A primary test command from the repo guide: the first ``test`` target, else any target."""
    guide = ctx.state.repo_guide
    if guide is None:
        return ""
    for target in guide.targets:
        if target.kind == "test":
            return target.command
    return guide.targets[0].command if guide.targets else ""


def _test_command(ctx: ImplCtx) -> str:
    """The command later turns run: the test-author's narrower one if set, else guide primary."""
    if ctx.state.wrote_tests and ctx.state.wrote_tests.test_command:
        return ctx.state.wrote_tests.test_command
    return _primary_test_command(ctx)


def _tests_authored(ctx: ImplCtx) -> bool:
    """Whether the test author actually wrote tests (a non-empty ``test_files``).

    The test author may decide no tests are warranted and return none; that run must not tell the
    implementer or reviewer that tests were written for them to satisfy.
    """
    wrote = ctx.state.wrote_tests
    return wrote is not None and bool(wrote.test_files)


def _plan_markdown(ctx: ImplCtx) -> str:
    """The approved plan's markdown view, pinned as ``<plan>`` in a coder/review system prompt.

    Rendered by :func:`plans.render_plan` over a transient (never persisted) approved
    :class:`~centaur.plans.StoredPlan` wrapping the loaded content, with the Requirements section
    omitted — the AC ride separately in the payload's ``requirements`` snapshot, so they are not
    double-rendered. Empty when no plan is loaded.
    """
    if ctx.state.plan is None:
        return ""
    transient = plans.StoredPlan(
        task_id=ctx.state.task_id,
        target_branch=ctx.state.target_branch,
        status=plans.PLAN_STATUS_APPROVED,
        content=ctx.state.plan,
    )
    return plans.render_plan(transient, include_requirements=False)


def _requirements_text(ctx: ImplCtx) -> str:
    """The requirements snapshot for a coder/review prompt (empty when absent)."""
    req = ctx.state.requirements
    return render_requirements_prompt(req) if req is not None else ""


def _repo_guide_payload(ctx: ImplCtx) -> dict[str, Any] | None:
    """The repo guide as a plain dict for a coder prompt (``None`` when discovery found nothing)."""
    return ctx.state.repo_guide.model_dump() if ctx.state.repo_guide else None


def _base_sha(ctx: ImplCtx) -> str:
    """The session's pinned base (never advanced): the child scopes its git diff with it."""
    session = ctx.state.session
    assert session is not None
    return session.manifest.base_sha


async def _write_tests(ctx: ImplCtx) -> WriteTestsResult:
    """Author the FAILING tests (TDD) on the session checkout, reflecting any review feedback."""
    feedback = _findings_text(ctx.state.review) if ctx.state.review else ""
    data = await _run_stage(
        ctx,
        stage="test_author",
        payload_extra={
            "plan_markdown": _plan_markdown(ctx),
            "requirements": _requirements_text(ctx),
            "repo_guide": _repo_guide_payload(ctx),
            "test_command": _primary_test_command(ctx),
            "review_feedback": feedback,
            "base_sha": _base_sha(ctx),
        },
        read_only=False,
    )
    result = WriteTestsResult.model_validate(data)
    ctx.state.wrote_tests = result
    return result


async def _implement(ctx: ImplCtx) -> ImplementResult:
    """Write the change + run tests on the session checkout, applying any prior review feedback."""
    feedback = _findings_text(ctx.state.review) if ctx.state.review else ""
    wrote = ctx.state.wrote_tests
    data = await _run_stage(
        ctx,
        stage="implementer",
        payload_extra={
            "plan_markdown": _plan_markdown(ctx),
            "requirements": _requirements_text(ctx),
            "repo_guide": _repo_guide_payload(ctx),
            "test_command": _test_command(ctx),
            "review_feedback": feedback,
            "context": ctx.state.context,
            "tests_authored": _tests_authored(ctx),
            "test_files": wrote.test_files if wrote else [],
            "base_sha": _base_sha(ctx),
        },
        read_only=False,
    )
    result = ImplementResult.model_validate(data)
    ctx.state.last_implement = result
    return result


async def _review(ctx: ImplCtx) -> ReviewResult:
    """Judge the current change against the plan (read-only turn over the session checkout).

    This is implement's fast inner review loop (the planner↔reviewer analog: a review pass is run
    every implement). Standalone ``centaur_verify`` is the separate executable, authoritative check.

    The session is an isolated clone with its own object store, so the reviewer works out the change
    itself with git (``git status``, ``git diff <base_sha>``, ``git log <base_sha>..HEAD``) against
    the session's pinned ``base_sha``, which the payload carries. Review runs before
    :func:`_finalize` commits, so the change is mostly uncommitted at this point.
    """
    summary = ctx.state.last_implement.summary if ctx.state.last_implement else ""
    data = await _run_stage(
        ctx,
        stage="reviewer",
        payload_extra={
            "plan_markdown": _plan_markdown(ctx),
            "requirements": _requirements_text(ctx),
            "implement_summary": summary,
            "base_sha": _base_sha(ctx),
            "tests_authored": _tests_authored(ctx),
        },
        read_only=True,
    )
    review = ReviewResult.model_validate(data)
    ctx.state.review = review
    ctx.state.review_loops += 1
    return review


@dataclass(frozen=True)
class _Approved: ...


@dataclass(frozen=True)
class _NeedsChanges: ...


async def _review_outcome(ctx: ImplCtx) -> _Approved | _NeedsChanges:
    """Branch after review: loop back to the TDD gate on changes (< max), else finalize."""
    review = ctx.state.review
    cfg = ctx.deps.settings.implement
    needs_changes = review is not None and not review.approved
    if needs_changes and ctx.state.review_loops <= cfg.max_review_loops:
        return _NeedsChanges()
    if review is not None and not review.approved:
        ctx.state.unresolved_findings = [f.model_dump() for f in review.findings]
    return _Approved()


async def _finalize(ctx: ImplCtx) -> ImplementResultOut:
    """Commit the change LOCALLY onto the session branch (no push, no PR). Terminal.

    implement never pushes and never opens a PR — ``land`` is the sole pusher. Committing locally is
    how the session carries committed state between steps (and makes a later handoff landable). The
    session checkout persists for a subsequent verify/implement/land; it is NOT removed here.

    The commit subject is the plan-derived ``plans.pr_title`` (``role: title``, no task id or
    tag); when an implement turn ran, the body is that run's ``ImplementResult.summary`` — what
    the run actually did, not just what the plan intended. ``commit_all_if_changed`` scrubs the
    session ``.git`` first — the child just had write access to it.
    """
    session = ctx.state.session
    assert session is not None
    plan = ctx.state.plan
    role = plan.role if plan else "feat"
    terse = plan.title if plan else ctx.state.slug
    title = plans.pr_title(role, terse)
    impl = ctx.state.last_implement
    committed = await asyncio.to_thread(
        workspace.commit_all_if_changed,
        session.worktree,
        title,
        body=impl.summary if impl else "",
        identity=session.identity,
    )
    return ImplementResultOut(
        status="ok",
        task_id=ctx.state.task_id,
        branch=session.worktree.branch,
        tests_passed=bool(impl and impl.tests_passed),
        review_verdict=ctx.state.review.verdict if ctx.state.review else "",
        unresolved_findings=len(ctx.state.unresolved_findings),
        committed=committed,
    )


# --- helpers -----


def _findings_text(review: ReviewResult) -> str:
    if review.approved or not review.findings:
        return ""
    lines = [
        f"- {f.observation} -> {f.suggestion}" + (f" ({f.location})" if f.location else "")
        for f in review.findings
    ]
    return "\n".join(lines)


def build_implement_graph() -> Graph:
    """Assemble the implement graph: topology declared here, node bodies above."""
    g: GraphBuilder = GraphBuilder(
        name="centaur_implement",
        state_type=ImplementState,
        deps_type=ImplementDeps,
        input_type=type(None),
        output_type=ImplementResultOut,
    )
    make_session = g.step(_make_session, node_id="make_session")
    warmup = g.step(_warmup, node_id="warmup")
    tdd_gate = g.step(_tdd_gate, node_id="tdd_gate")
    write_tests = g.step(_write_tests, node_id="write_tests")
    implement = g.step(_implement, node_id="implement")
    review = g.step(_review, node_id="review")
    finalize = g.step(_finalize, node_id="finalize")
    review_outcome = g.step(_review_outcome, node_id="review_outcome")

    g.add(
        g.edge_from(g.start_node).to(make_session),
        g.edge_from(make_session).to(warmup),
        g.edge_from(warmup).to(tdd_gate),
        g.edge_from(tdd_gate).to(
            g.decision()
            .branch(g.match(_WriteTests).to(write_tests))
            .branch(g.match(_SkipTests).to(implement))
        ),
        g.edge_from(write_tests).to(implement),
        g.edge_from(implement).to(review),
        g.edge_from(review).to(review_outcome),
        g.edge_from(review_outcome).to(
            g.decision()
            .branch(g.match(_NeedsChanges).to(tdd_gate))
            .branch(g.match(_Approved).to(finalize))
        ),
        g.edge_from(finalize).to(g.end_node),
    )
    return g.build()
