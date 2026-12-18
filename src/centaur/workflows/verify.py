"""The ``centaur_verify`` flow: on the given work session, run the repo's checks, judge, record.

verify is a single sandboxed turn (no multi-node graph): on the work session the tool's
``@requires(WORK_SESSION)`` opened (reuse-or-reconstruct, under the task's session lock), it runs
the project's OWN discovered check commands over a WRITABLE checkout, and judges the change against
an explicit rubric: exactly the task's requirements acceptance criteria (typed ``AC-N``, from
state.db's ``requirements`` row), with the caller's ``context`` as focus hints only. The parent then
reconciles the verdict to that rubric by name. The verdict carries the objective evidence it ran.
The verdict is NOT a stored manifest field — it is a projection: the tool records the full typed
verdict in its toollog ``result`` and a turnlog row, and ``land`` reads the latest verdict back from
that event log.

verify never pushes and never commits tracked content (it reads and runs); a commit its model makes
anyway is undone by the parent after the turn (:func:`centaur.workspace.undo_stray_commits`, content
kept), so it can never reach ``land`` under an identity that is not the host's. The session is an
isolated clone with its own object store, so the child works out the change itself with git against
the session's FIXED ``base_sha`` (carried in the payload) — stable across a carried-over local
session and a remote reconstruction.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from centaur import state, toollog, workspace
from centaur.agents.verify.types import CriterionVerdict, VerifyResult
from centaur.config import ReasoningEffort, Settings
from centaur.requirements import AcceptanceCriterion, render_requirements_prompt
from centaur.sandbox import AgentTurn, AgentTurnRunner, SandboxError
from centaur.sandbox.buildenv import BuildEnv, prepare_build_env
from centaur.sandbox.host import host_profile

_VERIFY_CHILD = "centaur.agents.verify.child"

_log = logging.getLogger(__name__)


@dataclass
class VerifyInputs:
    """Everything the verify flow needs, resolved by the tool."""

    target_repo: str
    task_id: str
    context: str = ""


@dataclass
class VerifyResultOut:
    """What the tool returns to the caller.

    ``result`` carries the full typed :class:`VerifyResult` so the tool can persist it in its
    toollog ``result`` payload; ``land`` reads it back from the event log (the verdict is a
    projection, not a stored manifest field). ``None`` only on the (unreached) error path.
    """

    status: str  # "ok" | "error"
    task_id: str
    verdict: str = ""
    criteria: list[AcceptanceCriterion] = field(default_factory=list)
    checks_passed: int = 0
    checks_total: int = 0
    findings: int = 0
    trace_id: str = ""
    result: VerifyResult | None = None


@dataclass
class VerifyDeps:
    settings: Settings
    runner: AgentTurnRunner | None = None


async def run_verify(
    inputs: VerifyInputs, session: workspace.WorkSession, deps: VerifyDeps
) -> VerifyResultOut:
    """Run the verify turn on ``session`` and record it (the verdict is a projection).

    The session is opened by the tool's ``@requires(WORK_SESSION)`` under the task's session lock,
    which stays held for this whole flow; verify never opens one itself. verify does not own the
    session's lifecycle either: the checkout persists for a later implement/land, and land removes
    it. The verdict is NOT persisted on the manifest — it is a projection the tool records in its
    toollog ``result`` (land reads it from there).
    """
    criteria, requirements_text = _resolve_criteria(deps, inputs)
    result, trace_id = await _run_turn(inputs, deps, session, criteria, requirements_text)
    passed = sum(1 for c in result.checks if c.passed)
    return VerifyResultOut(
        status="ok",
        task_id=inputs.task_id,
        verdict=result.verdict,
        criteria=list(result.criteria),
        checks_passed=passed,
        checks_total=len(result.checks),
        findings=len(result.findings),
        trace_id=trace_id,
        result=result,
    )


def _resolve_criteria(
    deps: VerifyDeps, inputs: VerifyInputs
) -> tuple[list[AcceptanceCriterion], str]:
    """The rubric to verify against: exactly the task's requirements AC (``AC-N``).

    Returns the AC plus the row's ``render_requirements_prompt`` text (description + AC), which the
    child pins as ``<requirements>`` in the system prompt; the row is read once. No caller or plan
    fallback. With no requirements row (verify-by-PR without a manifest) both are empty — an
    explicitly unguided verify, which the child treats as a general-quality judgment.
    """
    row = state.get_requirements(deps.settings.state_db, inputs.task_id)
    if row is None:
        return [], ""
    return list(row.acceptance_criteria), render_requirements_prompt(row)


def _reconcile(result: VerifyResult, criteria: list[AcceptanceCriterion]) -> VerifyResult:
    """Tie the model's verdict to the authoritative rubric by ``name``.

    ``criteria`` is replaced with the resolved rubric; a verdict naming an AC outside it is dropped
    with a warning; a rubric AC with no verdict is reported unmet with empty evidence. Each kept
    verdict carries the rubric's own criterion (so the description is authoritative, not echoed).
    An unguided run (empty rubric) keeps the model's own criteria/verdicts untouched.

    The overall ``verdict`` is tied to the reconciled criteria: if ANY rubric AC is unmet (the model
    said so, or it silently omitted one and we reconciled it to ``met=False``), the verdict is
    forced to ``"fail"``. A model cannot return ``pass`` while leaving an authoritative AC unmet
    (verify is the authoritative gate, and ``land`` renders this verdict as PASS/FAIL).
    """
    if not criteria:
        return result
    by_name: dict[str, CriterionVerdict] = {}
    for verdict in result.criteria_met:
        name = verdict.criterion.name
        if name not in {c.name for c in criteria}:
            _log.warning("verify: dropping a verdict for unknown criterion %s", name)
            continue
        by_name.setdefault(name, verdict)
    met = [
        by_name[c.name].model_copy(update={"criterion": c})
        if c.name in by_name
        else CriterionVerdict(criterion=c, met=False, evidence="")
        for c in criteria
    ]
    # Downgrade a pass that leaves any authoritative AC unmet (e.g. the model omitted a criterion,
    # reconciled above to met=False): an unmet rubric AC can never read as pass.
    overall = result.verdict
    if any(not v.met for v in met) and result.passed:
        unmet = sum(not v.met for v in met)
        _log.warning("verify: downgrading verdict to fail; %d rubric AC unmet", unmet)
        overall = "fail"
    return result.model_copy(
        update={"criteria": list(criteria), "criteria_met": met, "verdict": overall}
    )


async def _run_turn(
    inputs: VerifyInputs,
    deps: VerifyDeps,
    session: workspace.WorkSession,
    criteria: list[AcceptanceCriterion],
    requirements_text: str = "",
) -> tuple[VerifyResult, str]:
    """Run the sandboxed verify child over the writable session checkout; record a turnlog row."""
    settings = deps.settings
    # verify runs its OWN fully-resolved [verify] config (model + reasoning + budgets), independent
    # of [implement]; the verifier inherits [verify.defaults].
    rc = settings.resolved_model_config("verify.verifier")
    model_id = rc.model
    obs = settings.observability
    runner = deps.runner
    if runner is None:
        raise SandboxError("no sandbox runner is available for a verify turn")

    # The model descriptor (payload) + endpoint/key (child env); the child builds the model and
    # resolves its window/output budget from pydantic-ai.
    mt = settings.model_turn("verify.verifier")
    budget = settings.turn_budget("verify.verifier", mt)
    effort = mt.descriptor["thinking"]

    worktree = session.worktree
    # The repo guide is the task-independent cache in state.db's repo_guide table (keyed by
    # repo), which implement populated; verify reads the same. None when discovery found nothing.
    guide = state.get_repo_guide(settings.state_db, session.manifest.repo_key)
    build = prepare_build_env(settings, worktree.path, session.manifest.repo_key)
    turn = AgentTurn(
        module=_VERIFY_CHILD,
        model_base_url=mt.base_url,
        model_api_key=mt.api_key,
        read_roots=(worktree.path,),
        write_roots=(worktree.path,),  # writable: verify runs the suite (installs, caches, builds)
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
        "task_id": inputs.task_id,
        "target_repo": inputs.target_repo,
        "sandbox_protocol": sandbox_protocol,
        "context": inputs.context,
        "criteria": [c.model_dump() for c in criteria],
        "requirements": requirements_text,
        "repo_guide": guide.model_dump() if guide is not None else None,
        "base_sha": session.manifest.base_sha,
        "model": budget.model_block,
    }

    scratch_root = settings.state_dir / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="centaur-verify-", dir=scratch_root))
    # verify must not commit; bracket the turn so a commit the model makes anyway is undone (its
    # content kept) rather than landed as an identity that is not the host's.
    head_before = await asyncio.to_thread(workspace.session_head_sha, worktree)
    timer = toollog.TurnTimer()
    try:
        turn_result = await asyncio.to_thread(runner.run, turn, payload, scratch=scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    stray_commits = await asyncio.to_thread(workspace.undo_stray_commits, worktree, head_before)

    status = "ok" if (turn_result.ok and turn_result.result is not None) else "error"
    _record(
        deps,
        inputs,
        criteria,
        turn_result,
        timer,
        status,
        build,
        model_id=model_id,
        reasoning_effort=effort,
        stray_commits=stray_commits,
    )
    if status == "error":
        detail = turn_result.stderr.strip() or f"exit code {turn_result.exit_code}"
        raise SandboxError(f"verify turn failed: {detail}")
    data = dict(turn_result.result or {})
    trace_id = str(data.pop("_trace_id", "") or "")
    return _reconcile(VerifyResult.model_validate(data), criteria), trace_id


def _record(
    deps: VerifyDeps,
    inputs: VerifyInputs,
    criteria: list[AcceptanceCriterion],
    result: Any,
    timer: toollog.TurnTimer,
    status: str,
    build: BuildEnv | None = None,
    *,
    model_id: str,
    reasoning_effort: ReasoningEffort | None = None,
    stray_commits: int = 0,
) -> None:
    """Record one verify turn as a turnlog row (+ messagelog rows). Never raises (best-effort).

    ``model_id`` is verify's resolved [verify] model. ``stray_commits`` is how many commits the
    turn made itself and the parent undid; recorded only when non-zero.
    """
    settings = deps.settings
    metrics = result.metrics or {}
    runner = deps.runner

    def attributes() -> dict[str, Any]:
        verdict = ""
        checks_summary: list[dict[str, Any]] = []
        if result.result:
            verdict = str(result.result.get("verdict", ""))
            for check in result.result.get("checks", []) or []:
                checks_summary.append(
                    {"command": check.get("command"), "passed": check.get("passed")}
                )
        return {
            "stage": "verify",
            "task_id": inputs.task_id or None,
            "target_repo": inputs.target_repo or None,
            "repo_key": workspace.repo_name(inputs.target_repo) if inputs.target_repo else None,
            "model_id": model_id,
            "reasoning_effort": reasoning_effort,
            "criteria": [c.model_dump() for c in criteria] or None,
            "verdict": verdict or None,
            "checks": checks_summary or None,
            "exit_code": result.exit_code,
            "diagnostics": result.diagnostics,
            "stray_commits": stray_commits or None,
        }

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
        attributes=attributes,
        retention_days=settings.toollog.message_retention_days,
    )
