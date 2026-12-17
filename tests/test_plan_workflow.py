from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from _model_turn import assert_model_turn, forbid_parent_model, set_model_env, spy_derived_hosts
from centaur import plans, state, workspace
from centaur.config import (
    LLMConfig,
    PlanConfig,
    ReasoningEffort,
    ResolvedSandboxPolicy,
    ServerSettings,
    Settings,
    ToollogConfig,
)
from centaur.sandbox import AgentTurnResult, AgentTurnRunner
from centaur.workflows import plan as plan_wf
from centaur.workflows.plan import (
    PlanDeps,
    PlanMode,
    PlanResult,
    PlanState,
    build_plan_graph,
)
from centaur.workspace import Worktree

try:
    from _toollog_read import recent_tools
    from centaur import toollog
except (
    ImportError
):  # pre-implementation guard: fail per-test, not at collection. Drop once shipped.
    toollog = None  # type: ignore[assignment]

TARGET_REPO = "github.com/acme/target"
# A request + response in pydantic-ai's serialized message shape (all_messages_json, 2.68.0).
_MESSAGES: list[dict[str, Any]] = [
    {"parts": [{"content": "hi", "part_kind": "user-prompt"}], "kind": "request"},
    {
        "parts": [{"content": "plan", "part_kind": "text"}],
        "usage": {"input_tokens": 4000, "output_tokens": 242, "cache_read_tokens": 300},
        "model_name": "claude-opus",
        "kind": "response",
        "finish_reason": "stop",
    },
]


def _settings(
    tmp_path: Path, *, max_review_iterations: int = 0, context_repos: list[str] | None = None
) -> Settings:
    # Default the review loop OFF for the single-turn draft/revise/approve tests; loop tests pass an
    # explicit cap. (Production default is 3; see test_draft_review_loop_* for the loop behaviour.)
    server = ServerSettings(
        llm=LLMConfig(),
        plan=PlanConfig(max_review_iterations=max_review_iterations),
        context_repos=context_repos or [],
        toollog=ToollogConfig(message_retention_days=14),
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


class FakeRunner:
    """Stand in for ``AgentTurnRunner``: return structured plan/review output like the real child.

    ``review_verdicts`` scripts the reviewer: one verdict per review turn (default one approve). A
    draft with the default runs draft -> review(approve). A request_changes verdict carries one
    finding and loops the draft back through the planner.
    """

    def __init__(self, *, review_verdicts: list[str] | None = None) -> None:
        self.payloads: list[dict[str, Any]] = []
        self.turns: list[Any] = []
        self._reviews = review_verdicts or ["approve"]
        # The real runner exposes its resolved sandbox policy for prompt rendering + turn-log.
        self.policy = ResolvedSandboxPolicy()

    def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
        self.payloads.append(payload)
        self.turns.append(turn)
        mode = payload["mode"]
        if mode == "review":
            n = sum(1 for p in self.payloads if p["mode"] == "review")
            verdict = self._reviews[min(n - 1, len(self._reviews) - 1)]
            out: dict[str, Any] = plans.PlanReview(
                verdict=verdict,
                summary="Looks good." if verdict == "approve" else "Needs work.",
                answered_questions=["which colour? -> blue"] if verdict == "approve" else [],
                findings=[]
                if verdict == "approve"
                else [
                    plans.PlanReviewFinding(
                        observation="missing retry", suggestion="add backoff", location="app.py"
                    )
                ],
            ).model_dump()
        elif mode == "draft":
            out = plans.PlanContent(
                title="Widget Plan",
                executive_summary="Build the widget.",
                details="first body",
                open_questions=["which colour?"],
                components=["widget"],
                related=[],
            ).model_dump()
        else:  # revise (user-initiated or draft-loop replan)
            out = plans.PlanContent(
                title="Widget Plan",
                executive_summary="Build the widget, revised.",
                details=f"revised body: {payload['context']}",
                open_questions=[],
                components=["widget"],
                related=[],
            ).model_dump()
        # The real child tucks the trace id + updated message history under reserved keys.
        out["_trace_id"] = "deadbeefcafe0000deadbeefcafe0000"
        # Echo a per-agent history marker so tests can assert isolation + persistence: the parent
        # feeds this back as message_history on the next turn of the SAME agent.
        agent = "reviewer" if mode == "review" else "planner"
        out["_message_history"] = f"{agent}:{mode}"
        metrics = {
            "requests": 12,
            "tool_calls": 11,
            "total_tokens": 4242,
            "input_tokens": 4000,
            "output_tokens": 242,
            "reasoning_tokens": 7,
            "cache_hit_ratio": 0.6,
            "cache_read_tokens": 300,
            "cache_write_tokens": 40,
            "warnings": ["URGENT"],
            "messages": _MESSAGES,
        }
        diagnostics = {"exit_code": 0, "denials": [], "violations": []}
        return AgentTurnResult(
            exit_code=0,
            result=out,
            stdout="",
            stderr="",
            metrics=metrics,
            diagnostics=diagnostics,
        )

    def close(self) -> None:  # pragma: no cover - nothing to release in the fake
        pass


@pytest.fixture
def patched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Fake the git grounding side only. The plan flow is fully local now (no clone/commit/PR).

    Draft/revise check out the *target* repo read-only in a fresh ephemeral worktree to ground the
    planner; approve runs no git at all. ``create_worktree`` returns a target checkout (with a
    head_sha) and records creates/removes. ``commit_all``/``push_session_branch``/
    ``open_pull_request`` are stubbed as tripwires: the plan flow must NEVER call them (asserted in
    the approve test).
    """
    target_dir = tmp_path / "target-checkout"
    target_dir.mkdir()

    created: list[str] = []
    removed: list[Path] = []
    commits: list[str] = []
    pushes: list[str] = []
    pr_titles: list[str] = []

    def fake_create_worktree(remote: str, **kwargs: object) -> Worktree:
        created.append(remote)
        # Grounding checkout is detached (no branch); carries the grounded commit sha.
        return Worktree(
            repo="target", mirror=target_dir, path=target_dir, branch="", head_sha="abc1234"
        )

    monkeypatch.setattr(workspace, "create_worktree", fake_create_worktree)
    monkeypatch.setattr(workspace, "remove_worktree", lambda wt: removed.append(wt.path))
    monkeypatch.setattr(workspace, "default_branch", lambda mirror: "main")
    monkeypatch.setattr(workspace, "remote_default_branch", lambda remote, **_kw: "main")
    monkeypatch.setattr(workspace, "commit_all", lambda p, m: commits.append(m))
    monkeypatch.setattr(
        workspace, "push_session_branch", lambda wt: pushes.append(wt.branch), raising=False
    )
    monkeypatch.setattr(
        workspace,
        "open_pull_request",
        lambda p, **kw: pr_titles.append(str(kw.get("title", ""))) or "https://pr.example/1",
    )

    # Model keys are env-only; the parent never builds a model (the child does).
    set_model_env(monkeypatch)
    forbid_parent_model(monkeypatch)
    return {
        "target": target_dir,
        "commits": commits,
        "pushes": pushes,
        "created": created,
        "removed": removed,
        "pr_titles": pr_titles,
    }


async def _run(settings: Settings, state: PlanState, runner: FakeRunner | None) -> PlanResult:
    # No credential provider: a plan turn needs only the model key.
    deps = PlanDeps(settings=settings, runner=cast("AgentTurnRunner | None", runner))
    return await build_plan_graph().run(inputs=None, state=state, deps=deps)


def _turn_rows(settings: Settings) -> list[dict[str, Any]]:
    """Every turnlog row, newest first."""
    from sqlalchemy import select

    if not settings.toollog_db.exists():
        return []
    engine = toollog.open_db(settings.toollog_db)
    stmt = select(toollog.turnlog).order_by(toollog.turnlog.c.id.desc())
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings()]


def _message_rows(settings: Settings) -> list[dict[str, Any]]:
    from sqlalchemy import select

    if not settings.toollog_db.exists():
        return []
    engine = toollog.open_db(
        settings.toollog_db, message_retention_days=settings.toollog.message_retention_days
    )
    stmt = select(toollog.messagelog).order_by(
        toollog.messagelog.c.turn_uuid, toollog.messagelog.c.message_index
    )
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings()]


def _draft_state() -> PlanState:
    return PlanState(
        mode=PlanMode.DRAFT,
        context="please build a widget",
        target_repo=TARGET_REPO,
        task_id="task-1",
    )


async def test_draft_stores_plan_row_without_touching_git(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    settings = _settings(tmp_path)
    runner = FakeRunner()
    result = await _run(settings, _draft_state(), runner)

    assert result.mode is PlanMode.DRAFT
    assert result.status == "needs_review"
    # No caller branch given, so the draft defaults to the target repo's default branch (ls-remote).
    assert result.target_branch == "main"
    # The result carries the rendered plan markdown (a VIEW; no file is written).
    assert "# Widget Plan" in result.plan_markdown
    assert "## Details\n\nfirst body" in result.plan_markdown
    # No plan files exist anywhere under the state dir.
    assert list(settings.state_dir.glob("plans/**/*")) == []

    # Draft checked out the target repo read-only for grounding; it committed/pushed/PR'd NOTHING
    # (the plan flow is fully local) and removed its ephemeral worktree when done.
    assert patched["created"] == [TARGET_REPO]
    assert patched["commits"] == []
    assert patched["pushes"] == []
    assert patched["pr_titles"] == []
    assert patched["removed"] == [patched["target"]]

    # The canonical artifact is the state.db plan row.
    stored = state.get_plan(settings.state_db, "task-1")
    assert stored is not None
    assert stored.status == "draft"
    assert stored.target_branch == "main"
    assert stored.plan_commit == "abc1234"  # grounded commit recorded for drift reasoning
    assert stored.content.title == "Widget Plan"
    assert stored.content.details == "first body"
    # The child grounds in the read-only target checkout (mounted + exported) only: no MCP server
    # crosses the boundary.
    assert runner.turns[0].read_roots == (patched["target"],)
    assert runner.turns[0].target_worktree == patched["target"]
    assert runner.turns[0].write_roots == ()
    assert runner.payloads[0]["target_branch"] == "main"
    # The planner turn's trace id is surfaced (reserved key stripped before PlanContent validation).
    assert result.trace_id == "deadbeefcafe0000deadbeefcafe0000"
    # The grounded commit sha is surfaced for the (future) implementation phase.
    assert result.plan_commit == "abc1234"


async def test_revise_rewrites_plan_row_without_touching_git(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    settings = _settings(tmp_path)
    runner = FakeRunner()
    await _run(settings, _draft_state(), runner)

    # Revise is task_id-first; target_repo comes from the manifest (passed in by the tool).
    revise_state = PlanState(
        mode=PlanMode.REVISE,
        context="add a testing section",
        target_repo=TARGET_REPO,
        task_id="task-1",
        repo_key=workspace.repo_name(TARGET_REPO),
    )
    result = await _run(settings, revise_state, runner)

    assert result.mode is PlanMode.REVISE
    assert result.status == "needs_review"
    assert "revised body: add a testing section" in result.plan_markdown
    stored = state.get_plan(settings.state_db, "task-1")
    assert stored is not None
    assert stored.content.details == "revised body: add a testing section"
    assert stored.status == "draft"
    # Revise feeds the model the current plan as its markdown view (render_plan, no Requirements
    # section) read from the state.db row; the model still returns typed PlanContent.
    assert runner.payloads[-1]["mode"] == "revise"
    current = runner.payloads[-1]["current_plan"]
    assert "first body" in current
    _assert_markdown_plan(current)
    # Revise grounds in a fresh ephemeral worktree (draft + revise = two create_worktree calls, each
    # removed), and still touches no git write path.
    assert patched["created"] == [TARGET_REPO, TARGET_REPO]
    assert patched["removed"] == [patched["target"], patched["target"]]
    assert patched["commits"] == []


async def test_approve_flips_status_locally_without_touching_git(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    settings = _settings(tmp_path)
    runner = FakeRunner()
    await _run(settings, _draft_state(), runner)

    approve_state = PlanState(
        mode=PlanMode.APPROVE,
        context="",
        target_repo=TARGET_REPO,
        task_id="task-1",
        repo_key=workspace.repo_name(TARGET_REPO),
    )
    # Approve runs no model turn, so it is given no runner at all.
    result = await _run(settings, approve_state, None)

    assert result.mode is PlanMode.APPROVE
    assert result.status == "approved"

    # Approve is a LOCAL state flip on the plan row: status goes draft -> approved, content intact.
    stored = state.get_plan(settings.state_db, "task-1")
    assert stored is not None
    assert stored.status == "approved"
    assert stored.approved is True
    # The rendered markdown reflects the new status.
    assert 'status: "approved"' in result.plan_markdown

    # NO git whatsoever: approve cloned nothing beyond the draft's grounding checkout, and never
    # committed/pushed/opened a PR. No plan files are ever written.
    assert patched["created"] == [TARGET_REPO]  # only the draft's grounding checkout
    assert patched["commits"] == []
    assert patched["pushes"] == []
    assert patched["pr_titles"] == []
    assert list(settings.state_dir.glob("plans/**/*")) == []
    # Only the draft ran a turn.
    assert len(runner.payloads) == 1

    # The draft wrote a turnlog row (it ran a model). Approve runs no model turn, so the graph
    # writes NO turnlog row for it — approve's record is a tool-level toollog row, written by the
    # tool's tool_call scope (see test_tool_toollog / the tool-scope test below), not here.
    rows = _turn_rows(settings)
    assert {r["attributes"]["mode"] for r in rows} == {"draft"}


async def test_missing_plan_row_on_follow_up_is_reported(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    settings = _settings(tmp_path)
    approve_state = PlanState(
        mode=PlanMode.APPROVE,
        context="",
        target_repo=TARGET_REPO,
        task_id="task-9",
        repo_key=workspace.repo_name(TARGET_REPO),
    )
    with pytest.raises(FileNotFoundError, match="no plan found for task-9"):
        await _run(settings, approve_state, None)


async def test_concurrent_same_task_id_turns_run_in_parallel(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    import asyncio

    # Ephemeral unique-path worktrees let two turns on the SAME task run concurrently without
    # serialising on a shared checkout. (The mirror fetch is still guarded by its own flock inside
    # create_worktree; that is not exercised here.)
    concurrent = 0
    max_concurrent = 0
    release = asyncio.Event()

    class BlockingRunner(FakeRunner):
        def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
            nonlocal concurrent, max_concurrent
            concurrent += 1
            max_concurrent = max(max_concurrent, concurrent)
            while not release.is_set():
                import time

                time.sleep(0.01)
            concurrent -= 1
            return super().run(turn, payload, scratch=scratch)

    settings = _settings(tmp_path)
    runner = BlockingRunner()

    task_a = asyncio.create_task(_run(settings, _draft_state(), runner))
    task_b = asyncio.create_task(_run(settings, _draft_state(), runner))
    await asyncio.sleep(0.05)  # let both turns enter the blocking runner
    release.set()
    await asyncio.gather(task_a, task_b)

    assert max_concurrent == 2, "ephemeral worktrees should allow same-task turns to overlap"
    assert len(runner.payloads) == 2


async def test_draft_records_a_turn_row(tmp_path: Path, patched: dict[str, object]) -> None:
    settings = _settings(tmp_path)
    await _run(settings, _draft_state(), FakeRunner())

    rows = _turn_rows(settings)
    assert len(rows) == 1
    row = rows[0]
    # Concrete columns: universal metrics + identity + the five token columns + model.
    assert row["status"] == "ok"
    assert row["requests"] == 12
    assert row["tool_calls"] == 11
    assert row["total_tokens"] == 4242
    assert row["model"] == settings.agent_model("plan.planner")
    assert row["input_tokens"] == 4000
    assert row["output_tokens"] == 242
    assert row["reasoning_tokens"] == 7
    assert row["cache_read_tokens"] == 300
    assert row["cache_write_tokens"] == 40
    assert row["duration_ms"] is not None
    assert row["tool_uuid"]  # every turn carries a (possibly orphan) tool_uuid
    # Sandbox facts live in their own concrete JSON column, not in attributes.
    assert row["sandbox"] is not None
    assert "allowed_hosts" in row["sandbox"]
    # Everything else plan-specific lives in the attributes blob (JSON, auto-parsed).
    attrs = row["attributes"]
    assert attrs["mode"] == "draft"
    assert attrs["task_id"] == "task-1"
    assert attrs["target_repo"] == TARGET_REPO
    # Warnings are not the request-count soft cap: populating them never sets soft_limit_hit.
    assert "soft_limit_hit" not in attrs
    assert attrs["model_id"] == settings.agent_model("plan.planner")
    assert attrs["request_limit"] == settings.resolved_model_config("plan.planner").request_limit
    assert attrs["plan_commit"] == "abc1234"
    assert attrs["trace_id"] == "deadbeefcafe0000deadbeefcafe0000"
    assert attrs["diagnostics"] == {"exit_code": 0, "denials": [], "violations": []}
    # Derived ratios / soft-limit / warnings stay in attributes.
    assert attrs["cache_hit_ratio"] == 0.6
    assert attrs["warnings"] == ["URGENT"]
    # Messages and token breakdowns are OUT of attributes now (messages -> messagelog, tokens ->
    # concrete columns).
    assert "messages" not in attrs
    assert "input_tokens" not in attrs
    assert "total_tokens" not in attrs
    assert "cache_read_tokens" not in attrs
    assert "sandbox" not in attrs
    # The draft's message history lands in messagelog, one row per message, under this turn.
    msgs = [m for m in _message_rows(settings) if m["turn_uuid"] == row["turn_uuid"]]
    assert [m["message_index"] for m in msgs] == [0, 1]
    assert msgs[0]["kind"] == "request"
    assert msgs[1]["kind"] == "response"


async def test_failed_turn_is_recorded_with_error_status(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    from centaur.sandbox import SandboxError

    class FailingRunner(FakeRunner):
        def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
            return AgentTurnResult(
                exit_code=1, result=None, stdout="", stderr="boom", diagnostics={"exit_code": 1}
            )

    settings = _settings(tmp_path)
    with pytest.raises(SandboxError):
        await _run(settings, _draft_state(), FailingRunner())

    rows = _turn_rows(settings)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["attributes"]["exit_code"] == 1
    assert "boom" in (rows[0]["attributes"]["error"] or "")


async def test_failed_turn_keeps_its_child_messages_in_messagelog(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    # A failed child writes its captured messages to metrics.json: they land under the error row.
    from centaur.sandbox import SandboxError

    class FailingRunner(FakeRunner):
        def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
            return AgentTurnResult(
                exit_code=1,
                result=None,
                stdout="",
                stderr="boom",
                metrics={"model_attempts": 3, "messages": _MESSAGES},
                diagnostics={"exit_code": 1},
            )

    settings = _settings(tmp_path)
    with pytest.raises(SandboxError):
        await _run(settings, _draft_state(), FailingRunner())

    rows = _turn_rows(settings)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    msgs = [m for m in _message_rows(settings) if m["turn_uuid"] == rows[0]["turn_uuid"]]
    assert [m["kind"] for m in msgs] == ["request", "response"]


async def test_turn_recording_failure_does_not_fail_the_turn(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Telemetry is best-effort: if record_turn blows up, the plan turn still succeeds.
    def boom(*_a: object, **_k: object) -> bool:
        raise RuntimeError("db exploded")

    monkeypatch.setattr(plan_wf.toollog, "record_turn", boom)
    settings = _settings(tmp_path)
    result = await _run(settings, _draft_state(), FakeRunner())
    assert result.status == "needs_review"  # turn succeeded despite telemetry failure


# --- draft review loop ----------------------------------------------------------------------------


def _stages(runner: FakeRunner) -> list[str]:
    return [p["mode"] for p in runner.payloads]


async def test_draft_review_loop_auto_approves_on_consensus(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    # With the loop on, a draft runs the reviewer; an approve verdict auto-approves the plan.
    settings = _settings(tmp_path, max_review_iterations=3)
    runner = FakeRunner(review_verdicts=["approve"])
    result = await _run(settings, _draft_state(), runner)

    assert _stages(runner) == ["draft", "review"]
    assert result.status == "approved"
    assert result.review_verdict == "approve"
    assert result.review_iterations == 1
    # The stored plan row is auto-approved (consensus between planner and reviewer).
    stored = state.get_plan(settings.state_db, "task-1")
    assert stored is not None
    assert stored.status == "approved"
    assert stored.unresolved_review == []
    # One shared grounding worktree for the whole loop, created once and removed once.
    assert patched["created"] == [TARGET_REPO]
    assert patched["removed"] == [patched["target"]]
    # The reviewer row records the COMPLETED iteration count (the first review is iteration 1).
    rows = _turn_rows(settings)
    reviewer_rows = [r for r in rows if r["attributes"].get("agent") == "reviewer"]
    assert [r["attributes"]["review_iteration"] for r in reviewer_rows] == [1]


async def test_draft_review_loop_sends_changes_back_to_planner(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    # request_changes loops back through the planner (a revise-shaped turn), then re-reviews.
    settings = _settings(tmp_path, max_review_iterations=3)
    runner = FakeRunner(review_verdicts=["request_changes", "approve"])
    result = await _run(settings, _draft_state(), runner)

    assert _stages(runner) == ["draft", "review", "revise", "review"]
    assert result.status == "approved"
    assert result.review_iterations == 2
    # The replan turn was fed the reviewer's findings as its context.
    replan = next(p for p in runner.payloads if p["mode"] == "revise")
    assert "add backoff" in replan["context"]
    assert patched["removed"] == [patched["target"]]  # one shared worktree
    # Each reviewer row records the COMPLETED iteration count: first review -> 1, second -> 2.
    rows = _turn_rows(settings)
    # recent() is newest-first; order reviewer rows chronologically by insertion id.
    reviewer_rows = sorted(
        (r for r in rows if r["attributes"].get("agent") == "reviewer"),
        key=lambda r: r["id"],
    )
    assert [r["attributes"]["review_iteration"] for r in reviewer_rows] == [1, 2]
    # The internal replan is producer-marked so reflect can exclude it from invocation counts.
    replan_rows = [r for r in rows if r["attributes"].get("internal_replan")]
    assert len(replan_rows) == 1
    assert replan_rows[0]["attributes"]["mode"] == "revise"


def _assert_markdown_plan(current: str) -> None:
    assert "# Widget Plan" in current
    assert "## Details\n\nfirst body" in current
    assert "## Open questions" in current and "which colour?" in current
    # The AC are pinned separately, so they are not re-rendered here.
    assert "## Requirements" not in current


async def test_draft_review_loop_sends_the_plan_as_markdown(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    settings = _settings(tmp_path, max_review_iterations=3)
    runner = FakeRunner(review_verdicts=["request_changes", "approve"])
    await _run(settings, _draft_state(), runner)
    assert _stages(runner) == ["draft", "review", "revise", "review"]
    # Reviewer and replan both see the draft's plan rendered as markdown.
    _assert_markdown_plan(runner.payloads[1]["current_plan"])
    _assert_markdown_plan(runner.payloads[2]["current_plan"])
    assert "# Widget Plan" in runner.payloads[3]["current_plan"]


async def test_draft_review_loop_histories_are_isolated_and_persistent(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    # The crux: planner and reviewer keep SEPARATE, PERSISTENT histories. The FakeRunner echoes a
    # per-agent marker as its updated history; the parent must feed each agent back ONLY its own.
    settings = _settings(tmp_path, max_review_iterations=3)
    runner = FakeRunner(review_verdicts=["request_changes", "approve"])
    await _run(settings, _draft_state(), runner)

    by_mode = runner.payloads
    # Turn order: draft, review, revise (replan), review.
    draft, review1, replan, review2 = by_mode
    # First turns of each agent start with no history.
    assert draft.get("message_history") is None
    assert review1.get("message_history") is None
    # The planner's replan resumes the PLANNER history (set by draft), never the reviewer's.
    assert replan["message_history"] == "planner:draft"
    # The second review resumes the REVIEWER history (set by review1), never the planner's.
    assert review2["message_history"] == "reviewer:review"


async def test_draft_review_loop_records_unresolved_on_exhaustion(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    # Always request_changes: the loop exhausts max_review_iterations and proceeds-soft, recording
    # the unresolved findings in the plan, which stays draft (not auto-approved).
    settings = _settings(tmp_path, max_review_iterations=2)
    runner = FakeRunner(review_verdicts=["request_changes"])
    result = await _run(settings, _draft_state(), runner)

    # draft, then (review, revise) until the cap, then a final review that exhausts.
    assert runner.payloads[0]["mode"] == "draft"
    assert _stages(runner).count("review") == 3  # initial + 2 re-reviews after replans
    assert result.status == "needs_review"  # NOT auto-approved
    assert result.unresolved_findings == 1
    stored = state.get_plan(settings.state_db, "task-1")
    assert stored is not None
    assert stored.status == "draft"
    assert len(stored.unresolved_review) == 1
    assert stored.unresolved_review[0].observation == "missing retry"
    # The unresolved section renders in the returned markdown for the human.
    assert "## Unresolved review findings" in result.plan_markdown


async def test_draft_review_turn_uses_the_reviewer_model_and_budget(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    # The reviewer runs the configured review_model with its OWN (split) budget, not the planner's.
    settings = _settings(tmp_path, max_review_iterations=3)
    runner = FakeRunner(review_verdicts=["approve"])
    await _run(settings, _draft_state(), runner)

    review_payload = next(p for p in runner.payloads if p["mode"] == "review")
    assert review_payload["model"]["model_id"] == settings.agent_model("plan.reviewer")
    assert (
        review_payload["model"]["request_limit"]
        == settings.resolved_model_config("plan.reviewer").request_limit
    )
    draft_payload = runner.payloads[0]
    assert draft_payload["model"]["model_id"] == settings.agent_model("plan.planner")
    # No probe-derived window crosses: the child resolves it from pydantic-ai.
    assert "context_window" not in draft_payload["model"]
    # Reviewer turns are tagged in the turn-log so they're distinguishable from planner turns.
    rows = _turn_rows(settings)
    agents = {r["attributes"].get("agent") for r in rows}
    assert agents == {"planner", "reviewer"}


async def test_plan_rows_carry_repo_key(tmp_path: Path, patched: dict[str, object]) -> None:
    settings = _settings(tmp_path)
    runner = FakeRunner()
    await _run(settings, _draft_state(), runner)
    repo_key = workspace.repo_name(TARGET_REPO)
    common = {"task_id": "task-1", "repo_key": repo_key, "target_repo": TARGET_REPO}
    await _run(
        settings,
        PlanState(mode=PlanMode.REVISE, context="more", **common),
        runner,
    )
    await _run(
        settings,
        PlanState(mode=PlanMode.APPROVE, context="", **common),
        None,
    )

    rows = _turn_rows(settings)
    # Approve runs no model, so only draft + revise wrote turns; task_id/repo_key stay on turns.
    assert {r["attributes"]["mode"] for r in rows} == {"draft", "revise"}
    expected = workspace.repo_name(TARGET_REPO)
    for row in rows:
        assert row["attributes"]["task_id"] == "task-1"
        assert row["attributes"]["repo_key"] == expected


# --- tool-call scope (centaur_plan writes one toollog row; its turns share its tool_uuid) --------


@pytest.fixture
def plan_tool(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> tuple[Settings, FakeRunner]:
    """Drive the ``centaur_plan`` MCP tool end to end with the fake runner."""
    from centaur.tools import plan as plan_tool_mod

    settings = _settings(tmp_path, max_review_iterations=3)
    runner = FakeRunner(review_verdicts=["request_changes", "approve"])

    monkeypatch.setattr(plan_tool_mod, "load_settings", lambda: settings)
    monkeypatch.setattr(plan_tool_mod, "AgentTurnRunner", lambda *_a, **_k: runner)
    return settings, runner


def _tool_rows(settings: Settings, tool: str) -> list[dict[str, Any]]:
    return [r for r in recent_tools(settings.toollog_db) if r["tool"] == tool]


async def test_plan_tool_draft_turns_share_one_tool_uuid(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, runner = plan_tool
    _seed_manifest_and_requirements(settings)
    payload = await centaur_plan(context="please build a widget", task_id="task-1")
    assert [p["mode"] for p in runner.payloads] == ["draft", "review", "revise", "review"]

    tools = _tool_rows(settings, "centaur_plan")
    assert len(tools) == 1
    call = tools[0]
    # toollog.status is the call-outcome column (ok/error), uniform across tools; the plan's
    # domain status (approved/needs_review) stays in the result payload, not the column.
    assert call["status"] == "ok"
    assert payload["status"] == "approved"
    assert call["result"] == payload
    assert call["attributes"]["task_id"] == "task-1"
    assert call["attributes"]["mode"] == "draft"
    assert call["attributes"]["target_repo"] == TARGET_REPO
    assert call["attributes"]["repo_key"] == workspace.repo_name(TARGET_REPO)
    assert call["manifest_id"] == "task-1"
    # A draft requires a pre-existing manifest; it writes the canonical plan row.
    manifest = state.get_manifest(settings.state_db, "task-1")
    assert manifest is not None
    assert manifest.target_repo == TARGET_REPO
    assert manifest.base_sha == ""
    stored = state.get_plan(settings.state_db, "task-1")
    assert stored is not None
    assert stored.content.title == "Widget Plan"
    # The draft returns the rendered markdown (a VIEW of the row), not a plan path.
    assert "# Widget Plan" in str(payload["plan_markdown"])

    turns = _turn_rows(settings)
    # planner (draft), reviewer x2, and the internal replan: all children of the one call.
    assert len(turns) == 4
    assert {t["tool_uuid"] for t in turns} == {call["tool_uuid"]}
    assert {t["attributes"].get("agent") for t in turns} == {"planner", "reviewer"}
    assert sum(1 for t in turns if t["attributes"].get("internal_replan")) == 1
    # Each model turn's messages are in messagelog (not attributes); sandbox in its own column.
    msgs = _message_rows(settings)
    for t in turns:
        assert "messages" not in t["attributes"]
        assert t["sandbox"] is not None
        assert [m["message_index"] for m in msgs if m["turn_uuid"] == t["turn_uuid"]] == [0, 1]
    # The helper join supplies the tool name.
    joined = toollog.turns_for(settings.toollog_db, [call["tool_uuid"]])
    assert {t["tool"] for t in joined} == {"centaur_plan"}


async def test_plan_tool_approve_writes_one_tool_row_and_no_turns(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, _runner = plan_tool
    _seed_manifest_and_requirements(settings)
    await centaur_plan(context="please build a widget", task_id="task-1")
    turns_before = len(_turn_rows(settings))
    # Approve is task_id-first.
    approved = await centaur_plan(task_id="task-1", approve=True)

    tools = _tool_rows(settings, "centaur_plan")
    assert len(tools) == 2  # one per call: draft, approve
    approve_row = next(r for r in tools if r["attributes"].get("mode") == "approve")
    assert approve_row["result"] == approved
    # toollog.status is the call-outcome column (ok/error), uniform across tools; the plan's
    # domain status (approved/needs_review) stays in the result payload, not the column.
    assert approve_row["status"] == "ok"
    assert approved["status"] == "approved"
    assert approve_row["attributes"]["task_id"] == "task-1"
    # The approved plan row is readable and gates implement.
    stored = state.get_plan(settings.state_db, "task-1")
    assert stored is not None and stored.approved
    # Approve runs no model turn.
    assert len(_turn_rows(settings)) == turns_before
    assert toollog.turns_for(settings.toollog_db, [approve_row["tool_uuid"]]) == []


async def test_plan_draft_preserves_a_pinned_target_branch(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    # A manifest pinned target_branch='release' earlier; a plan draft (which never writes the
    # manifest) must plan against the pinned branch.
    from centaur.tools.plan import centaur_plan

    settings, _runner = plan_tool
    _seed_manifest_and_requirements(settings, target_branch="release")
    await centaur_plan(context="please build a widget", task_id="task-1")

    manifest = state.get_manifest(settings.state_db, "task-1")
    assert manifest is not None
    assert manifest.target_branch == "release"
    stored = state.get_plan(settings.state_db, "task-1")
    assert stored is not None
    assert stored.target_branch == "release"  # the plan row uses the manifest's pinned branch


# --- requirements are the authoritative input; plan is not a creation point ----------------------


def _seed_manifest_and_requirements(
    settings: Settings,
    *,
    target_branch: str = "",
    criteria: list[str] | None = None,
    description: str = "Build the widget for the dashboard.",
) -> None:
    from centaur.requirements import Requirements, assign_names

    state.put_manifest(
        settings.state_db,
        state.Manifest(task_id="task-1", target_repo=TARGET_REPO, target_branch=target_branch),
    )
    state.put_requirements(
        settings.state_db,
        Requirements(
            task_id="task-1",
            description=description,
            acceptance_criteria=assign_names(
                ["widget renders", "widget has a retry"] if criteria is None else criteria
            ),
        ),
    )


async def test_plan_draft_without_manifest_fails_with_no_toollog_row(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, runner = plan_tool
    with pytest.raises(ValueError, match="no manifest"):
        await centaur_plan(context="please build a widget", task_id="task-1")
    assert _tool_rows(settings, "centaur_plan") == []
    assert runner.payloads == []


async def test_plan_draft_without_requirements_fails_with_an_error_row(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, runner = plan_tool
    state.put_manifest(settings.state_db, state.Manifest(task_id="task-1", target_repo=TARGET_REPO))
    with pytest.raises(ValueError, match="centaur_manifest_create"):
        await centaur_plan(context="please build a widget", task_id="task-1")
    rows = _tool_rows(settings, "centaur_plan")
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert runner.payloads == []
    assert state.get_plan(settings.state_db, "task-1") is None


async def test_plan_draft_with_description_only_requirements_fails_with_an_error_row(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, runner = plan_tool
    _seed_manifest_and_requirements(settings, criteria=[])
    with pytest.raises(ValueError, match="centaur_manifest_create"):
        await centaur_plan(context="please build a widget", task_id="task-1")
    rows = _tool_rows(settings, "centaur_plan")
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert runner.payloads == []


async def test_plan_draft_never_writes_the_manifest(
    plan_tool: tuple[Settings, FakeRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, _runner = plan_tool
    _seed_manifest_and_requirements(settings)
    calls: list[object] = []
    real_put = state.put_manifest

    def spy(db: Path, row: state.Manifest) -> state.Manifest:
        calls.append(row)
        return real_put(db, row)

    monkeypatch.setattr(state, "put_manifest", spy)
    await centaur_plan(context="please build a widget", task_id="task-1")
    assert calls == []


async def test_plan_draft_context_is_optional_focus_hints(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    # The requirements are the "what"; a draft's context is optional focus hints.
    from centaur.tools.plan import centaur_plan

    settings, runner = plan_tool
    _seed_manifest_and_requirements(settings)
    payload = await centaur_plan(task_id="task-1")
    assert payload["mode"] == "draft"
    assert runner.payloads[0]["mode"] == "draft"


async def test_plan_planner_and_reviewer_payloads_carry_the_requirements(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, runner = plan_tool
    _seed_manifest_and_requirements(settings)
    await centaur_plan(context="focus on the api", task_id="task-1")
    assert [p["mode"] for p in runner.payloads] == ["draft", "review", "revise", "review"]
    for payload in runner.payloads:
        text = str(payload["requirements"])
        assert "Build the widget for the dashboard." in text
        assert "AC-1" in text and "widget renders" in text
        assert "AC-2" in text and "widget has a retry" in text


async def test_plan_mode_is_draft_without_a_plan_row_and_revise_with_one(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, runner = plan_tool
    _seed_manifest_and_requirements(settings)
    first = await centaur_plan(context="focus", task_id="task-1")
    assert first["mode"] == "draft"
    n_before = len(runner.payloads)
    second = await centaur_plan(context="add a testing section", task_id="task-1")
    assert second["mode"] == "revise"
    assert runner.payloads[n_before]["mode"] == "revise"
    modes = [r["attributes"]["mode"] for r in _tool_rows(settings, "centaur_plan")]
    assert sorted(modes) == ["draft", "revise"]
    # Revise payload also carries the requirements.
    assert "AC-1" in str(runner.payloads[n_before]["requirements"])


async def test_plan_revise_requires_feedback(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, _runner = plan_tool
    _seed_manifest_and_requirements(settings)
    await centaur_plan(context="focus", task_id="task-1")
    with pytest.raises(ValueError, match="feedback"):
        await centaur_plan(task_id="task-1")


async def test_plan_markdown_renders_the_requirements(
    plan_tool: tuple[Settings, FakeRunner],
) -> None:
    from centaur.tools.plan import centaur_plan

    settings, _runner = plan_tool
    _seed_manifest_and_requirements(settings)
    payload = await centaur_plan(context="focus", task_id="task-1")
    md = str(payload["plan_markdown"])
    assert "## Requirements" in md
    assert "AC-1" in md and "widget renders" in md


# --- reasoning effort in the per-turn model payload ----------------------------------------------


def _effort_settings(
    tmp_path: Path,
    *,
    llm: dict[str, Any] | None = None,
    plan_reasoning: ReasoningEffort | None = None,
    review_reasoning: ReasoningEffort | None = None,
) -> Settings:
    from centaur.config import ModelConfig

    server = ServerSettings(
        llm=LLMConfig(**(llm or {})),
        plan=PlanConfig(
            max_review_iterations=3,
            planner=ModelConfig(reasoning=plan_reasoning),
            reviewer=ModelConfig(model="anthropic:claude-sonnet-5-5", reasoning=review_reasoning),
        ),
        context_repos=[],
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


async def test_planner_and_reviewer_payloads_carry_their_own_effort(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _effort_settings(tmp_path, plan_reasoning="high", review_reasoning="medium")
    runner = FakeRunner(review_verdicts=["approve"])
    await _run(settings, _draft_state(), runner)

    draft_payload = runner.payloads[0]
    review_payload = next(p for p in runner.payloads if p["mode"] == "review")
    assert draft_payload["model"]["thinking"] == "high"
    assert review_payload["model"]["thinking"] == "medium"
    # The effort is recorded on the turn row so toollog can correlate it with reasoning_tokens.
    by_agent = {r["attributes"].get("agent"): r for r in _turn_rows(settings)}
    assert by_agent["planner"]["attributes"]["reasoning_effort"] == "high"
    assert by_agent["reviewer"]["attributes"]["reasoning_effort"] == "medium"


async def test_plan_payload_effort_inherits_llm_default(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _effort_settings(tmp_path, llm={"default_reasoning": "low"}, plan_reasoning="high")
    runner = FakeRunner(review_verdicts=["approve"])
    await _run(settings, _draft_state(), runner)
    assert runner.payloads[0]["model"]["thinking"] == "high"
    review_payload = next(p for p in runner.payloads if p["mode"] == "review")
    assert review_payload["model"]["thinking"] == "low"


async def test_plan_payload_effort_is_none_when_unconfigured(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _effort_settings(tmp_path)
    runner = FakeRunner(review_verdicts=["approve"])
    await _run(settings, _draft_state(), runner)
    for payload in runner.payloads:
        assert "thinking" in payload["model"]
        assert payload["model"]["thinking"] is None


async def test_plan_effort_is_sent_unfiltered_as_thinking(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    # No runtime supported_effort() drop: the configured effort is sent as the generic thinking
    # setting (config-time validity is a separate preflight concern).
    settings = _effort_settings(tmp_path, plan_reasoning="xhigh", review_reasoning="none")
    runner = FakeRunner(review_verdicts=["approve"])
    result = await _run(settings, _draft_state(), runner)
    assert result.status in {"needs_review", "approved"}
    assert runner.payloads[0]["model"]["thinking"] == "xhigh"
    review_payload = next(p for p in runner.payloads if p["mode"] == "review")
    assert review_payload["model"]["thinking"] == "none"


# --- model descriptor crosses in the payload; key + endpoint on the AgentTurn ------------------


async def test_plan_turns_carry_only_the_model_descriptor(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    settings = _settings(tmp_path, max_review_iterations=3)
    runner = FakeRunner(review_verdicts=["approve"])
    await _run(settings, _draft_state(), runner)
    for payload, turn in zip(runner.payloads, runner.turns, strict=True):
        agent = "plan.reviewer" if payload["mode"] == "review" else "plan.planner"
        assert_model_turn(payload, turn, settings, agent)
        assert turn.model_api_key == "sk-ant-test"
        assert turn.model_base_url is None  # native: no endpoint crosses


async def test_plan_gateway_turn_carries_the_gateway_url_and_key(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.config import ModelConfig

    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "sk-gw")
    server = ServerSettings(
        llm=LLMConfig(backend="gateway", gateway={"base_url": "https://litellm.example.com/v1"}),
        plan=PlanConfig(
            defaults=ModelConfig(model="claude-opus-5-5"),
            reviewer=ModelConfig(model="claude-sonnet-5-5"),
        ),
        implement={
            "defaults": ModelConfig(model="claude-opus-5-5"),
            "reviewer": ModelConfig(model="claude-sonnet-5-5"),
        },
        verify={"defaults": ModelConfig(model="claude-opus-5-5")},
        reflect={"defaults": ModelConfig(model="claude-sonnet-5-5")},
        context_repos=[],
        state_dir=str(tmp_path / "state"),
    )
    settings = Settings(path=tmp_path / "config.toml", server=server)
    runner = FakeRunner()
    await _run(settings, _draft_state(), runner)
    assert_model_turn(runner.payloads[0], runner.turns[0], settings, "plan.planner")
    assert runner.payloads[0]["model"]["backend"] == "gateway"
    assert runner.payloads[0]["model"]["model_id"] == "claude-opus-5-5"
    assert runner.turns[0].model_base_url == "https://litellm.example.com/v1"
    assert runner.turns[0].model_api_key == "sk-gw"


async def test_plan_derived_hosts_are_the_model_hosts_only(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = spy_derived_hosts(monkeypatch)
    settings = _settings(tmp_path)
    await _run(settings, _draft_state(), FakeRunner())
    expected = settings.model_hosts
    assert settings.model_hosts == ("api.anthropic.com",)
    assert {kind for kind, _ in seen} == {"describe", "sandbox_attributes"}
    for _kind, hosts in seen:
        assert hosts == expected


# --- turn telemetry goes through toollog.record_turn_safe -----------------------------------------


async def test_plan_turns_are_written_by_record_turn_safe(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from _turn_spy import spy_record_turn_safe

    calls = spy_record_turn_safe(monkeypatch)
    settings = _settings(tmp_path)
    await _run(settings, _draft_state(), FakeRunner())
    rows = _turn_rows(settings)
    assert rows and len(calls) == len(rows)
    for call in calls:
        attrs = call["attributes"]
        assert attrs["agent"] in {"planner", "reviewer"}
        assert attrs["mode"]
        assert attrs["task_id"] == "task-1"
        assert call["sandbox"] is not None
        assert call["retention_days"] == settings.toollog.message_retention_days


async def test_plan_sandbox_assembly_error_is_swallowed(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> dict[str, object]:
        raise RuntimeError("sandbox facts broke")

    monkeypatch.setattr(plan_wf.toollog, "sandbox_attributes", boom)
    settings = _settings(tmp_path)
    result = await _run(settings, _draft_state(), FakeRunner())
    assert result.status == "needs_review"
    assert _turn_rows(settings) == []


def _assert_retry_budget(payload: dict[str, Any], rc: Any) -> None:
    """The turn payload's ``model`` dict carries the resolved transient-retry policy + timeout."""
    model = payload["model"]
    assert model["model_attempts"] == rc.model_attempts
    assert model["model_backoff_seconds"] == rc.model_backoff_seconds
    assert model["timeout_seconds"] == rc.timeout_seconds


async def test_plan_payloads_carry_the_model_retry_policy(
    tmp_path: Path, patched: dict[str, object]
) -> None:
    settings = _settings(tmp_path, max_review_iterations=3)
    runner = FakeRunner(review_verdicts=["approve"])
    await _run(settings, _draft_state(), runner)
    draft = runner.payloads[0]
    review = next(p for p in runner.payloads if p["mode"] == "review")
    _assert_retry_budget(draft, settings.resolved_model_config("plan.planner"))
    _assert_retry_budget(review, settings.resolved_model_config("plan.reviewer"))
    assert draft["model"]["timeout_seconds"] == 2400.0


# --- plan tool: the runner is pinned to the model hosts only --------------------------------------


async def test_plan_tool_runner_is_pinned_to_the_model_hosts_only(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.tools import plan as plan_tool_mod
    from centaur.tools.plan import centaur_plan

    settings = _settings(tmp_path)
    runner = FakeRunner()
    hosts: list[tuple[str, ...]] = []

    def _runner(*args: str, **_kw: object) -> FakeRunner:
        hosts.append(args)
        return runner

    monkeypatch.setattr(plan_tool_mod, "load_settings", lambda: settings)
    monkeypatch.setattr(plan_tool_mod, "AgentTurnRunner", _runner)
    _seed_manifest_and_requirements(settings)
    await centaur_plan(context="", task_id="task-1")
    assert hosts == [settings.model_hosts]


# --- clone-based context_repos: shallow read-only checkouts as extra read roots -----------------


def _git_repo(path: Path, files: dict[str, str]) -> str:
    import subprocess

    path.mkdir(parents=True)

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)

    run("init", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    for name, body in files.items():
        (path / name).write_text(body)
    run("add", "-A")
    run("commit", "-m", "init")
    return str(path)


# Captured at import, before any fixture monkeypatches the module.
_REAL_CREATE_WORKTREE = workspace.create_worktree
_REAL_REMOVE_WORKTREE = workspace.remove_worktree


@pytest.fixture
def context_clones(
    patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> dict[str, list[Any]]:
    """Keep the faked target checkout but clone context repos for real (local origins).

    Wraps the ``patched`` fake: the target repo still gets the fake checkout; any other remote goes
    through the REAL ``create_worktree`` (the mirror/worktree machinery) and is recorded together
    with its kwargs, as is every removal.
    """
    fake_create = workspace.create_worktree
    fake_remove = workspace.remove_worktree
    real_create = _REAL_CREATE_WORKTREE
    real_remove = _REAL_REMOVE_WORKTREE
    calls: list[Any] = []
    removed: list[Any] = []

    def create(remote: str, **kwargs: Any) -> Worktree:
        if remote == TARGET_REPO:
            return fake_create(remote, **kwargs)
        calls.append((remote, kwargs))
        return real_create(remote, **kwargs)

    def remove(wt: Worktree) -> None:
        if wt.path == patched["target"]:
            fake_remove(wt)
            return
        removed.append(wt.path)
        real_remove(wt)

    monkeypatch.setattr(workspace, "create_worktree", create)
    monkeypatch.setattr(workspace, "remove_worktree", remove)
    return {"calls": calls, "removed": removed}


async def test_draft_mounts_context_repo_checkouts_as_shared_read_roots(
    tmp_path: Path, patched: dict[str, object], context_clones: dict[str, list[Any]]
) -> None:
    brain = _git_repo(tmp_path / "brain", {"NOTES.md": "handbook notes\n"})
    settings = _settings(tmp_path, max_review_iterations=3, context_repos=[brain])
    runner = FakeRunner(review_verdicts=["request_changes", "approve"])
    await _run(settings, _draft_state(), runner)

    # One shallow, mirror-backed checkout for the whole draft+review loop.
    assert len(context_clones["calls"]) == 1
    remote, kwargs = context_clones["calls"][0]
    assert remote == brain
    assert kwargs.get("shallow") is True
    assert not kwargs.get("branch")  # detached, read-only grounding

    modes = [p["mode"] for p in runner.payloads]
    assert modes == ["draft", "review", "revise", "review"]
    roots = {turn.read_roots for turn in runner.turns}
    assert len(roots) == 1, "planner and reviewer share one set of context checkouts"
    (read_roots,) = roots
    assert read_roots[0] == patched["target"]
    assert len(read_roots) == 2
    ctx_path = Path(read_roots[1])
    for turn in runner.turns:
        assert turn.target_worktree == patched["target"]
        assert turn.write_roots == ()
        assert ctx_path not in turn.write_roots

    for payload in runner.payloads:
        assert payload["context_repos"] == [{"repo": brain, "path": str(ctx_path)}]

    # The checkout held the repo's content, and it is gone once the draft ends.
    assert context_clones["removed"] == [ctx_path]
    assert not ctx_path.exists()


async def test_draft_skips_an_unclonable_context_repo_with_a_warning(
    tmp_path: Path,
    patched: dict[str, object],
    context_clones: dict[str, list[Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    good = _git_repo(tmp_path / "good", {"README.md": "good\n"})
    bad = str(tmp_path / "does-not-exist")
    settings = _settings(tmp_path, context_repos=[bad, good])
    runner = FakeRunner()
    with caplog.at_level("WARNING"):
        result = await _run(settings, _draft_state(), runner)

    assert result.status == "needs_review"
    read_roots = runner.turns[0].read_roots
    assert read_roots[0] == patched["target"]
    assert len(read_roots) == 2
    entries = runner.payloads[0]["context_repos"]
    assert [e["repo"] for e in entries] == [good]
    assert entries[0]["path"] == str(read_roots[1])
    assert any(bad in rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING")


async def test_draft_succeeds_when_every_context_repo_fails(
    tmp_path: Path,
    patched: dict[str, object],
    context_clones: dict[str, list[Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings(
        tmp_path, context_repos=[str(tmp_path / "missing"), "not a reference at all"]
    )
    runner = FakeRunner()
    with caplog.at_level("WARNING"):
        result = await _run(settings, _draft_state(), runner)
    assert result.status == "needs_review"
    assert runner.turns[0].read_roots == (patched["target"],)
    assert not runner.payloads[0].get("context_repos")
    warned = " ".join(r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    assert "missing" in warned
    assert "not a reference at all" in warned


async def test_draft_with_no_context_repos_mounts_nothing_extra(
    tmp_path: Path, patched: dict[str, object], context_clones: dict[str, list[Any]]
) -> None:
    settings = _settings(tmp_path)
    assert settings.context_repos == []
    runner = FakeRunner()
    await _run(settings, _draft_state(), runner)
    assert context_clones["calls"] == []
    assert runner.turns[0].read_roots == (patched["target"],)
    assert not runner.payloads[0].get("context_repos")


async def test_context_checkouts_resolve_bare_references_to_ssh(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A bare host/org/repo reference reaches create_worktree as its SSH clone URL, shallow.
    seen: list[tuple[str, dict[str, Any]]] = []
    fake_create = workspace.create_worktree

    def create(remote: str, **kwargs: Any) -> Worktree:
        if remote != TARGET_REPO:
            seen.append((remote, kwargs))
        return fake_create(remote, **kwargs)

    monkeypatch.setattr(workspace, "create_worktree", create)
    settings = _settings(tmp_path, context_repos=["github.com/acme/brain"])
    await _run(settings, _draft_state(), FakeRunner())
    assert [(r, k.get("shallow")) for r, k in seen] == [("git@github.com:acme/brain.git", True)]


async def test_context_checkouts_use_their_own_identity_profile_for_transport(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.config import IdentityProfile

    seen: dict[str, workspace.Identity | None] = {}
    fake_create = workspace.create_worktree

    def create(remote: str, **kwargs: Any) -> Worktree:
        if remote != TARGET_REPO:
            seen[remote] = kwargs.get("identity")
        return fake_create(remote, **kwargs)

    monkeypatch.setattr(workspace, "create_worktree", create)
    monkeypatch.setattr(workspace, "_ssh_hostname", lambda alias: alias)  # no ssh -G
    settings = _settings(tmp_path, context_repos=["github.com/acme/brain", "github.com/x/y"])
    settings.server.identities = {"github.com/acme": IdentityProfile(ssh_key="~/.ssh/id_acme")}
    await _run(settings, _draft_state(), FakeRunner())
    acme = seen["git@github.com:acme/brain.git"]
    assert acme is not None and acme.key == "github.com/acme"
    assert seen["git@github.com:x/y.git"] is None


async def test_api_key_command_resolves_parent_side_and_never_crosses(
    tmp_path: Path, patched: dict[str, object], monkeypatch: pytest.MonkeyPatch, fake_proxy: Any
) -> None:
    import json

    from centaur.sandbox import runner as runner_mod

    command = "printf 'tok-from-cmd'"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    server = ServerSettings(
        llm=LLMConfig(anthropic={"api_key_command": command}),
        context_repos=[],
        state_dir=str(tmp_path / "state"),
    )
    settings = Settings(path=tmp_path / "config.toml", server=server)
    runner = FakeRunner()
    await _run(settings, _draft_state(), runner)
    turn = runner.turns[0]
    assert turn.model_api_key == "tok-from-cmd"
    assert command not in json.dumps(runner.payloads[0], default=str)

    env = dict(runner_mod._child_env(turn, tmp_path, fake_proxy()))
    assert env.get("CENTAUR_MODEL_KEY") == "tok-from-cmd"
    assert not any(command in v for v in env.values())
    assert not any("api_key_command" in k.lower() for k in env)
