from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from _model_turn import assert_model_turn, forbid_parent_model, set_model_env, spy_derived_hosts
from centaur import state, workspace
from centaur.config import (
    BuildenvConfig,
    ImplementConfig,
    LLMConfig,
    ModelConfig,
    ResolvedSandboxPolicy,
    ServerSettings,
    Settings,
    ToollogConfig,
)
from centaur.plans import PlanContent
from centaur.sandbox import AgentTurnResult, AgentTurnRunner
from centaur.workflows.implement import (
    ImplementDeps,
    ImplementResultOut,
    ImplementState,
    build_implement_graph,
)

try:
    from _toollog_read import recent_tools
    from centaur import toollog
except (
    ImportError
):  # pre-implementation guard: fail per-test, not at collection. Drop once shipped.
    toollog = None  # type: ignore[assignment]

# A request + response in pydantic-ai's serialized message shape (all_messages_json, 2.68.0).
_MESSAGES: list[dict[str, Any]] = [
    {"parts": [{"content": "go", "part_kind": "user-prompt"}], "kind": "request"},
    {
        "parts": [{"content": "done", "part_kind": "text"}],
        "usage": {"input_tokens": 600, "output_tokens": 40},
        "model_name": "claude-opus",
        "kind": "response",
        "finish_reason": "stop",
    },
]


def _init_origin(path: Path) -> str:
    path.mkdir(parents=True)

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)

    run("init", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (path / "README.md").write_text("hi\n")
    run("add", "-A")
    run("commit", "-m", "init")
    bare = path.parent / "origin.git"
    subprocess.run(
        ["git", "clone", "--bare", str(path), str(bare)], check=True, capture_output=True
    )
    return str(bare)


def _settings(
    tmp_path: Path,
    *,
    context_repos: list[str] | None = None,
    buildenv: BuildenvConfig | None = None,
) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        implement=ImplementConfig(max_review_loops=2),
        context_repos=context_repos or [],
        toollog=ToollogConfig(message_retention_days=14),
        state_dir=str(tmp_path / "state"),
        buildenv=buildenv or BuildenvConfig(),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


# A per-stage scripted runner: returns the structured result each implement stage expects, and (for
# the coder stages) mutates the writable worktree so finalize has a real change to commit.
class FakeRunner:
    def __init__(
        self,
        *,
        review_verdicts: list[str] | None = None,
        discover_empty: bool = False,
        tests_fail_as_expected: bool = True,
        no_tests: bool = False,
        worktree: Path | None = None,
        commits_in: frozenset[str] = frozenset(),
    ) -> None:
        self.stages: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        # Records whether each warmup turn ran in warmup-only mode (cache hit) or full discover.
        self.warmup_only: list[bool] = []
        self._reviews = review_verdicts or ["approve"]
        self._discover_empty = discover_empty
        self._tests_fail_as_expected = tests_fail_as_expected
        self._no_tests = no_tests
        self._worktree = worktree
        # Stages whose fake child runs ``git commit`` itself (a stray commit the parent undoes).
        self._commits_in = commits_in
        self.policy = ResolvedSandboxPolicy()

    def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
        stage = payload["stage"]
        self.stages.append(stage)
        self.payloads.append(payload)
        if stage == "test_author" and self._no_tests:
            out: dict[str, Any] = {
                "summary": "No tests warranted: the change only removes dead code.",
                "test_files": [],
                "tests_added": [],
                "tests_fail_as_expected": False,
                "test_command": "",
                "notes": "",
            }
        elif stage == "test_author":
            out = {
                "summary": "Wrote failing tests for the widget.",
                "test_files": ["test_widget.py"],
                "tests_added": ["test_widget_returns_42"],
                "tests_fail_as_expected": self._tests_fail_as_expected,
                "test_command": "uv run pytest test_widget.py -q",
                "notes": "",
            }
        elif stage == "discoverer":
            warmup_only = bool(payload.get("warmup_only"))
            self.warmup_only.append(warmup_only)
            if warmup_only:
                # Warmup-only mode: the parent injected the cached guide; echo it back (per the
                # agent contract) so the node's RepoGuide.model_validate is unchanged.
                injected = dict(payload["repo_guide"])
                injected["notes"] = "warmed from cache"
                out = injected
            else:
                out = {
                    "summary": "" if self._discover_empty else "python via uv",
                    "targets": []
                    if self._discover_empty
                    else [
                        {
                            "name": "unit",
                            "kind": "test",
                            "command": "uv run pytest -q",
                            "setup": ["uv sync"],
                            "paths": [],
                            "notes": "",
                        }
                    ],
                    "conventions": "",
                    "notes": "no checks found" if self._discover_empty else "detected uv",
                }
        elif stage == "implementer":
            if self._worktree is not None:
                (self._worktree / "widget.py").write_text("print('x')\n")
            out = {
                "summary": "Implemented the widget.",
                "files_changed": ["widget.py"],
                "tests_passed": True,
                "notes": "",
            }
        elif stage == "reviewer":
            n_reviews = sum(1 for s in self.stages if s == "reviewer")
            verdict = self._reviews[min(n_reviews - 1, len(self._reviews) - 1)]
            out = {
                "verdict": verdict,
                "summary": "Looks ok." if verdict == "approve" else "Needs work.",
                "findings": []
                if verdict == "approve"
                else [{"observation": "bug", "suggestion": "fix it", "location": "widget.py"}],
            }
        else:  # pragma: no cover
            raise AssertionError(f"unexpected stage {stage!r}")
        if stage in self._commits_in and self._worktree is not None:
            _sandbox_commit(self._worktree, f"{stage}: did it myself")
        out["_trace_id"] = "cafe" * 8
        return AgentTurnResult(
            exit_code=0,
            result=out,
            stdout="",
            stderr="",
            metrics={
                "requests": 5,
                "tool_calls": 4,
                "total_tokens": 1000,
                "input_tokens": 600,
                "output_tokens": 400,
                "messages": _MESSAGES,
            },
            diagnostics={"denials": []},
        )

    def close(self) -> None:  # pragma: no cover
        pass


def _sandbox_commit(worktree: Path, message: str) -> None:
    """``git commit`` all changes as the sandbox identity, as a stray child commit would."""
    subprocess.run(["git", "add", "-A"], cwd=worktree, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=centaur-sandbox", "-c", "user.email=sandbox@centaur.invalid"]
        + ["-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", message],
        cwd=worktree,
        check=True,
        capture_output=True,
    )


@pytest.fixture(autouse=True)
def _model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Model keys are env-only; the parent never builds a model (the child does).
    set_model_env(monkeypatch)
    forbid_parent_model(monkeypatch)


def _open_session(settings: Settings, state: ImplementState) -> workspace.WorkSession:
    """Open the task's work session as ``@requires(WORK_SESSION, pin_base=True)`` would."""
    return workspace.open_work_session(
        state.target_repo,
        state.task_id,
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
        base=state.target_branch or None,
    )


async def _run(settings: Settings, state: ImplementState, runner: FakeRunner) -> ImplementResultOut:
    # No credential provider: an implement turn needs only the model key. The tool hands the graph
    # the session its @requires(WORK_SESSION) opened; the graph never opens one itself.
    if state.session is None:
        state.session = _open_session(settings, state)
    deps = ImplementDeps(settings=settings, runner=cast("AgentTurnRunner | None", runner))
    return await build_implement_graph().run(inputs=None, state=state, deps=deps)


async def test_graph_runs_on_the_given_session_without_opening_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    st = _state(remote)
    st.session = _open_session(settings, st)

    def no_open(*_a: object, **_k: object) -> workspace.WorkSession:
        raise AssertionError("the implement graph must use the session it is given")

    monkeypatch.setattr(workspace, "open_work_session", no_open)
    runner = FakeRunner(review_verdicts=["approve"], worktree=st.session.worktree.path)
    result = await _run(settings, st, runner)
    assert result.status == "ok"
    assert result.branch == "task-5"
    assert result.committed is True


async def test_graph_without_a_session_fails_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    opened: list[str] = []

    def no_open(*_a: object, **_k: object) -> workspace.WorkSession:
        opened.append("open")
        raise AssertionError("the implement graph must not open a session")

    monkeypatch.setattr(workspace, "open_work_session", no_open)
    runner = FakeRunner(review_verdicts=["approve"], worktree=_session_worktree(settings, remote))
    deps = ImplementDeps(settings=settings, runner=cast("AgentTurnRunner | None", runner))
    with pytest.raises(ValueError, match="session"):
        await build_implement_graph().run(inputs=None, state=_state(remote), deps=deps)
    assert opened == []
    assert runner.stages == []


async def _run_in_call(
    settings: Settings, state: ImplementState, runner: FakeRunner
) -> tuple[ImplementResultOut, str]:
    """Run the graph inside a ``centaur_implement`` tool-call scope; return (result, tool_uuid)."""
    async with toollog.tool_call(settings.toollog_db, "centaur_implement") as call:
        result = await _run(settings, state, runner)
        call.result = {"status": result.status}
    return result, call.tool_uuid


def _turn_rows(settings: Settings) -> list[dict[str, Any]]:
    """Every turnlog row, newest first."""
    from sqlalchemy import select

    if not settings.toollog_db.exists():
        return []
    engine = toollog.open_db(settings.toollog_db)
    stmt = select(toollog.turnlog).order_by(toollog.turnlog.c.id.desc())
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings()]


def _plan(*, tests_required: bool = True) -> PlanContent:
    return PlanContent(
        role="feat",
        title="add widget",
        executive_summary="Add a widget.",
        details="Add a widget to the app.",
        tests_required=tests_required,
        test_plan=["widget returns 42"] if tests_required else [],
    )


def _state(target_repo: str, *, tests_required: bool = True, **kw: Any) -> ImplementState:
    base: dict[str, Any] = {
        "target_repo": target_repo,
        "task_id": "task-5",
        "context": "build a widget",
        "plan": _plan(tests_required=tests_required),
    }
    base.update(kw)
    return ImplementState(**base)


def _session_worktree(settings: Settings, remote: str, task_id: str = "task-5") -> Path:
    return settings.worktrees_dir / workspace.repo_name(remote) / task_id


def _cached_guide(settings: Settings, remote: str) -> Any:
    """The repo guide cached in state.db's repo_guide table for this repo (None if absent)."""
    return state.get_repo_guide(settings.state_db, workspace.repo_name(remote))


def _manifest_guide(settings: Settings, remote: str, task_id: str = "task-5") -> Any:
    """The repo guide a verify would read for this task (same repo-keyed cache)."""
    return _cached_guide(settings, remote)


async def test_run_attaches_session_discovers_implements_reviews_and_commits(
    tmp_path: Path,
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(review_verdicts=["approve"], worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote), runner)

    # No compose turn: the first stage is warmup (full discover+warm). No PR stage.
    assert runner.stages == ["discoverer", "test_author", "implementer", "reviewer"]
    assert runner.warmup_only == [False]
    assert result.status == "ok"
    assert result.branch == "task-5"
    assert result.tests_passed is True
    assert result.review_verdict == "approve"
    # implement commits LOCALLY (never pushes). The change is on the session branch.
    assert result.committed is True
    log = subprocess.run(
        ["git", "log", "--oneline", "-1"],
        cwd=_session_worktree(settings, remote),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert log.split(" ", 1)[1].strip() == "feat: add widget"
    # The discovered repo guide is cached in state.db's repo_guide table for a later verify.
    guide = _manifest_guide(settings, remote)
    assert guide is not None
    assert guide.targets[0].command == "uv run pytest -q"
    assert guide.targets[0].setup == ["uv sync"]


async def test_coder_and_reviewer_payloads_carry_the_requirements_snapshot(
    tmp_path: Path,
) -> None:
    # The requirements row (loaded once by the tool onto the state) is the definition of done: the
    # parent renders a snapshot into every write_tests / implement / review payload.
    from centaur.requirements import Requirements, assign_names

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    requirements = Requirements(
        task_id="task-5",
        description="The app needs a widget that answers.",
        acceptance_criteria=assign_names(["widget returns 42", "widget is documented"]),
    )
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote, requirements=requirements), runner)

    by_stage = {p["stage"]: p for p in runner.payloads}
    for stage in ("test_author", "implementer", "reviewer"):
        text = str(by_stage[stage]["requirements"])
        assert "The app needs a widget that answers." in text, stage
        assert "AC-1" in text and "widget returns 42" in text, stage
        assert "AC-2" in text and "widget is documented" in text, stage


async def test_coder_and_reviewer_payloads_carry_a_markdown_plan_without_requirements(
    tmp_path: Path,
) -> None:
    # The plan is pinned in the child's system prompt as the deterministic render_plan markdown
    # view (not model_dump_json), with its own Requirements section omitted: the AC ride
    # separately in the payload's `requirements` snapshot, so they are never double-rendered.
    import json

    from centaur.requirements import Requirements, assign_names

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    requirements = Requirements(
        task_id="task-5",
        description="The app needs a widget that answers.",
        acceptance_criteria=assign_names(["widget returns 42"]),
    )
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote, requirements=requirements), runner)

    by_stage = {p["stage"]: p for p in runner.payloads}
    for stage in ("test_author", "implementer", "reviewer"):
        payload = by_stage[stage]
        assert "plan_json" not in payload, stage
        plan_md = str(payload["plan_markdown"])
        assert "# add widget" in plan_md, stage
        assert "## Executive summary\n\nAdd a widget." in plan_md, stage
        assert "## Details\n\nAdd a widget to the app." in plan_md, stage
        assert "## Tests" in plan_md and "widget returns 42" in plan_md, stage
        assert "## Requirements" not in plan_md, stage
        assert "The app needs a widget that answers." not in plan_md, stage
        with pytest.raises(json.JSONDecodeError):
            json.loads(plan_md)
        # The rendered requirements still ride alongside, separately.
        assert "AC-1" in str(payload["requirements"]), stage


async def test_no_push_and_no_pr_remote_has_no_branch(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    # implement is NOT the pusher: origin never gets the work branch.
    mirror = settings.repos_dir / workspace.repo_name(remote)
    assert not workspace.remote_branch_exists(mirror, "task-5")


async def test_review_loop_reenters_tdd_gate_until_approved(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(
        review_verdicts=["request_changes", "approve"],
        worktree=_session_worktree(settings, remote),
    )
    result = await _run(settings, _state(remote), runner)
    # Superstate: review re-entry hits the TDD gate, re-authoring tests before implementing again.
    assert runner.stages == [
        "discoverer",
        "test_author",
        "implementer",
        "reviewer",
        "test_author",
        "implementer",
        "reviewer",
    ]
    assert result.status == "ok"
    assert result.unresolved_findings == 0


async def test_review_loop_proceeds_soft_after_max(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)  # max_review_loops = 2
    runner = FakeRunner(
        review_verdicts=["request_changes"], worktree=_session_worktree(settings, remote)
    )
    result = await _run(settings, _state(remote), runner)
    assert runner.stages.count("reviewer") == 3
    assert result.status == "ok"  # proceed-soft: still finalizes
    assert result.unresolved_findings == 1


async def test_tests_not_required_skips_write_tests_stage(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote, tests_required=False), runner)
    assert runner.stages == ["discoverer", "implementer", "reviewer"]
    assert result.status == "ok"


async def test_tests_required_loop_reauthors_tests_each_iteration(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(
        review_verdicts=["request_changes", "approve"],
        worktree=_session_worktree(settings, remote),
    )
    await _run(settings, _state(remote, tests_required=True), runner)
    assert runner.stages.count("test_author") == runner.stages.count("implementer") == 2


async def test_test_author_returning_no_tests_is_not_reported_as_authored(tmp_path: Path) -> None:
    # The test author may decide no tests are warranted. That run must not tell the implementer or
    # reviewer that tests were written for them to satisfy.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(no_tests=True, worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote, tests_required=True), runner)
    assert result.status == "ok"
    by_stage = {p["stage"]: p for p in runner.payloads}
    assert by_stage["implementer"]["tests_authored"] is False
    assert by_stage["reviewer"]["tests_authored"] is False


async def test_test_author_writing_tests_is_reported_as_authored(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote, tests_required=True), runner)
    by_stage = {p["stage"]: p for p in runner.payloads}
    assert by_stage["implementer"]["tests_authored"] is True
    assert by_stage["implementer"]["test_files"] == ["test_widget.py"]
    assert by_stage["reviewer"]["tests_authored"] is True


async def test_discover_with_no_targets_proceeds_soft(tmp_path: Path) -> None:
    # Discovery is proceed-soft: an empty guide (no verified checks) does NOT abort the run — the
    # change still gets implemented and reviewed (a docs change needs no test command).
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(discover_empty=True, worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote), runner)
    assert result.status == "ok"
    assert "implementer" in runner.stages
    # An empty guide (no targets) is NOT cached, so a transient/empty discovery self-heals on the
    # next full run rather than being pinned.
    assert _cached_guide(settings, remote) is None


async def test_rerun_reuses_the_session(tmp_path: Path) -> None:
    # implement can be run repeatedly against the same work session (e.g. with added context).
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    first_runner = FakeRunner(worktree=wt)
    first = await _run(settings, _state(remote), first_runner)
    assert first.committed
    # First run (fresh session) discovers for real.
    assert "discoverer" in first_runner.stages
    # Second run reuses the same checkout path AND skips warmup entirely: the env is already built
    # in place and the manifest carries the repo guide, so no warmup agent turn runs.
    second_runner = FakeRunner(worktree=wt)
    second = await _run(settings, _state(remote, context="address verify finding"), second_runner)
    assert second.status == "ok"
    assert second.branch == "task-5"
    assert "discoverer" not in second_runner.stages
    # No standalone "skipped" row is written for the skip (it is flagged on a turn that runs).
    rows = _turn_rows(settings)
    assert not any(r["status"] == "skipped" for r in rows)


async def test_reused_session_rewarms_when_the_warmup_marker_is_absent(tmp_path: Path) -> None:
    # A reused checkout only proves the TREE survived, not that a prior warmup COMPLETED
    # (one that raised before installing deps still leaves the tree). The per-repo repo_guide cache
    # does not imply this session was warmed. So the cheap no-warmup skip is gated on a
    # per-session success marker; if it is missing, the session must re-warm rather than run tests
    # and implement against a half-built env.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    first = await _run(settings, _state(remote), FakeRunner(worktree=wt))
    assert first.committed
    # Simulate a prior warmup that did NOT complete: the checkout exists (reused) and the repo guide
    # is cached, but the success marker is gone. The marker is PARENT-ONLY (under the state dir, not
    # inside the child-writable checkout) so a child can't symlink it to a host file.
    marker = settings.state_dir / "warmup" / f"{workspace.repo_name(remote)}__task-5"
    assert marker.is_file()  # the successful first run wrote it
    assert ".git" not in marker.parts  # never inside the untrusted checkout
    marker.unlink()
    second_runner = FakeRunner(worktree=wt)
    second = await _run(settings, _state(remote, context="retry"), second_runner)
    assert second.status == "ok"
    # The fix: without the marker, warmup runs again (no cheap skip) to rebuild the env.
    assert "discoverer" in second_runner.stages
    assert marker.is_file()  # and the re-warm re-records success


async def test_reconstructed_session_clears_a_stale_landed_marker(tmp_path: Path) -> None:
    # The parent-only marker outlives remove_work_session, so it must be bound to
    # the checkout GENERATION. Sequence: implement+land task-5 (marker written), the checkout is
    # torn down but the marker survives, then task-5 is reopened as a NEW generation
    # (reused=False). The stale marker must be cleared so this generation's NEXT run cannot skip
    # setup unwarmed.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    first = await _run(settings, _state(remote), FakeRunner(worktree=wt))
    assert first.committed
    marker = settings.state_dir / "warmup" / f"{workspace.repo_name(remote)}__task-5"
    assert marker.is_file()
    # Simulate land teardown: the local checkout is removed, the parent-only marker survives.
    shutil.rmtree(wt)
    assert marker.is_file()  # outlived teardown, as designed
    # Reopen as a fresh generation (no local checkout -> reused=False). The node must drop the stale
    # marker before warming; a FULL warmup runs (the new tree is cold), re-writing a fresh marker.
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote), runner)
    assert result.status == "ok"
    assert "discoverer" in runner.stages  # not skipped on the stale marker


async def test_cache_miss_runs_full_warmup_and_writes_cache(tmp_path: Path) -> None:
    # Case 4: a fresh (non-reused) session with no cache runs a FULL warmup turn and writes the
    # cross-task repo_guide cache (state.db) with the discovered guide.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    assert _cached_guide(settings, remote) is None
    result = await _run(settings, _state(remote), runner)
    assert result.status == "ok"
    assert runner.stages[0] == "discoverer"
    assert runner.warmup_only == [False]  # full discover, not warmup-only
    # The repo_guide cache now exists with the discovered guide.
    cached = _cached_guide(settings, remote)
    assert cached is not None
    assert cached.targets[0].command == "uv run pytest -q"


async def test_cache_hit_on_fresh_session_runs_warmup_only_and_persists_manifest(
    tmp_path: Path,
) -> None:
    # Case 3: a prior task warmed the repo cache; a NEW task (same repo) gets a fresh,
    # non-reused session that is a cache HIT -> a warmup-only turn runs (no fresh discovery is
    # forced). The cached guide (keyed by repo) is what a later verify reads.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    # First task seeds the cache.
    first = FakeRunner(worktree=_session_worktree(settings, remote, "task-5"))
    await _run(settings, _state(remote), first)
    assert _cached_guide(settings, remote) is not None

    # Second task, same repo: fresh worktree (not reused) -> cache hit -> warmup-only.
    second = FakeRunner(worktree=_session_worktree(settings, remote, "task-6"))
    result = await _run(settings, _state(remote, task_id="task-6"), second)
    assert result.status == "ok"
    assert second.warmup_only == [True]  # warmup-only mode, no fresh holistic discovery
    # The repo-keyed cached guide (which a verify on task-6 would read) carries the command.
    guide = _manifest_guide(settings, remote, "task-6")
    assert guide is not None
    assert guide.targets[0].command == "uv run pytest -q"


async def test_rediscover_forces_full_warmup_and_overwrites_cache(tmp_path: Path) -> None:
    # Case 1: rediscover=True forces a full discover+warm even with a warm cache, overwriting it.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    # Seed the cache with a prior task.
    await _run(settings, _state(remote), FakeRunner(worktree=_session_worktree(settings, remote)))
    assert _cached_guide(settings, remote) is not None

    # A new task with rediscover=True must run a FULL warmup (not warmup-only).
    runner = FakeRunner(worktree=_session_worktree(settings, remote, "task-6"))
    result = await _run(settings, _state(remote, task_id="task-6", rediscover=True), runner)
    assert result.status == "ok"
    assert runner.warmup_only == [False]  # forced full discovery despite the warm cache
    # The cache is overwritten (still non-empty).
    cached = _cached_guide(settings, remote)
    assert cached is not None
    assert cached.targets[0].command == "uv run pytest -q"


async def test_empty_guide_is_not_cached(tmp_path: Path) -> None:
    # A transient/empty discovery (no targets) is NOT written to the cache, so it self-heals on the
    # next full run rather than being pinned.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(discover_empty=True, worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote), runner)
    assert result.status == "ok"
    assert _cached_guide(settings, remote) is None


async def test_cache_disabled_never_reads_or_writes(tmp_path: Path) -> None:
    # With [implement].discover_cache off, every run is a full discovery and the cache is untouched.
    remote = _init_origin(tmp_path / "origin")
    server = ServerSettings(
        llm=LLMConfig(),
        implement=ImplementConfig(max_review_loops=2, discover_cache=False),
        state_dir=str(tmp_path / "state"),
    )
    settings = Settings(path=tmp_path / "config.toml", server=server)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    assert runner.warmup_only == [False]
    assert _cached_guide(settings, remote) is None


def test_graph_builds() -> None:
    assert build_implement_graph() is not None


def _git_log(worktree: Path, fmt: str) -> str:
    return subprocess.run(
        ["git", "log", "-1", f"--format={fmt}"],
        cwd=worktree,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


async def test_finalize_commit_has_plan_subject_summary_body_and_host_author(
    tmp_path: Path,
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    runner = FakeRunner(worktree=wt)
    result = await _run(settings, _state(remote), runner)
    assert result.committed is True

    # Subject is plan-derived (`role: title`, no task id or @-tag); body is what the run did.
    assert _git_log(wt, "%s") == "feat: add widget"
    assert _git_log(wt, "%b") == "Implemented the widget."
    # Authored and committed wholly as the host operator: author matches committer, with no
    # centaur author override applied.
    assert _git_log(wt, "%an") == _git_log(wt, "%cn")
    assert _git_log(wt, "%ae") == _git_log(wt, "%ce")
    assert _git_log(wt, "%an") != "centaur"


async def test_implement_rows_carry_repo_key_and_model_id(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    await _run(settings, _state(remote), FakeRunner(worktree=wt))
    # A rerun skips warmup; its turns must carry repo_key too.
    await _run(settings, _state(remote, context="again"), FakeRunner(worktree=wt))

    rows = _turn_rows(settings)
    assert rows
    repo_key = workspace.repo_name(remote)
    for row in rows:
        attrs = row["attributes"]
        assert attrs["task_id"] == "task-5"
        assert attrs["repo_key"] == repo_key
        assert row["status"] != "skipped"
        # Each row carries its own stage's resolved model (the reviewer runs the cheaper sonnet).
        stage = attrs["stage"]
        assert attrs["model_id"] == settings.agent_model(f"implement.{stage}")


async def test_payload_carries_only_the_model_descriptor(tmp_path: Path) -> None:
    # No probe-derived limits cross: the child resolves window + output budget from pydantic-ai.
    # The descriptor rides the payload; the key + endpoint ride the AgentTurn (child env).
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = RecordingRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    assert runner.payloads
    for payload, turn in zip(runner.payloads, runner.turns, strict=True):
        assert_model_turn(payload, turn, settings, f"implement.{payload['stage']}")
        assert payload["model"]["backend"] == "native"
        assert turn.model_api_key == "sk-ant-test"
        assert turn.model_base_url is None


async def test_derived_hosts_are_the_model_hosts_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = spy_derived_hosts(monkeypatch)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    expected = settings.model_hosts
    assert settings.model_hosts == ("api.anthropic.com",)
    assert {kind for kind, _ in seen} == {"describe", "sandbox_attributes"}
    for _kind, hosts in seen:
        assert hosts == expected


# ---------------------------------------------------------------------------------------
# Build env: __deps__ caches, host-config reuse, JDK selection (parent-side, FakeRunner)
# ---------------------------------------------------------------------------------------

_POM_RELEASE_17 = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <groupId>com.example</groupId>
  <artifactId>svc</artifactId>
  <version>1.0</version>
  <properties>
    <maven.compiler.release>17</maven.compiler.release>
  </properties>
</project>
"""


class RecordingRunner(FakeRunner):
    """FakeRunner that records each turn and whether its scratch existed mid-turn.

    ``payloads`` is recorded by the base ``FakeRunner.run``; this subclass only adds the
    per-turn ``turns`` and ``scratches`` tracking.
    """

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.turns: list[Any] = []
        self.scratches: list[Path] = []

    def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
        assert scratch.is_dir()
        self.turns.append(turn)
        self.scratches.append(scratch)
        return super().run(turn, payload, scratch=scratch)


@pytest.fixture
def temp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated host HOME (with a git identity so the local commit still works)."""
    from centaur.sandbox import buildenv

    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("[user]\n\tname = t\n\temail = t@example.com\n")
    monkeypatch.setenv("HOME", str(home))
    for var in ("NPM_CONFIG_USERCONFIG", "PIP_CONFIG_FILE", "GIT_CONFIG_GLOBAL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(buildenv, "_java_home", lambda _release: None)
    return home


def _init_maven_origin(path: Path) -> str:
    remote = _init_origin(path)
    subprocess.run(
        ["git", "clone", remote, str(path.parent / "push")], check=True, capture_output=True
    )
    push = path.parent / "push"

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=push, check=True, capture_output=True)

    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (push / "pom.xml").write_text(_POM_RELEASE_17)
    run("add", "-A")
    run("commit", "-m", "pom")
    run("push", "origin", "HEAD:main")
    return remote


async def test_turn_carries_persistent_deps_root_and_scratch_is_removed(
    tmp_path: Path, temp_home: Path
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = RecordingRunner(worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote), runner)
    assert result.status == "ok"
    assert runner.turns
    repo_deps = settings.deps_dir / workspace.repo_name(remote)
    for turn in runner.turns:
        # The repo's own cache under __deps__, never __deps__ itself.
        assert turn.deps_root == repo_deps
        # No host .m2/settings.xml and no pom -> nothing reused, and the turn still ran.
        assert turn.host_maven_settings is None
        assert turn.maven_build is False
        assert turn.java_home is None
    # The repo's cache persists across turns/runs; every per-turn scratch is gone.
    assert repo_deps.is_dir()
    for scratch in runner.scratches:
        assert not scratch.exists()
    # The prompt's sandbox protocol names the repo's dependency cache.
    for payload in runner.payloads:
        assert str(repo_deps) in payload["sandbox_protocol"]


async def test_sandbox_protocol_names_the_configured_npm_registry(
    tmp_path: Path, temp_home: Path
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(
        tmp_path, buildenv=BuildenvConfig(npm_registry="https://npm.example.test/")
    )
    runner = RecordingRunner(worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote), runner)
    assert result.status == "ok"
    assert runner.payloads
    for payload in runner.payloads:
        assert "npm.example.test" in payload["sandbox_protocol"]


async def test_host_maven_settings_is_located_when_present(tmp_path: Path, temp_home: Path) -> None:
    (temp_home / ".m2").mkdir()
    host_settings = temp_home / ".m2" / "settings.xml"
    host_settings.write_text("<settings><servers/></settings>")
    remote = _init_maven_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = RecordingRunner(worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote), runner)
    assert result.status == "ok"
    for turn in runner.turns:
        assert turn.host_maven_settings == host_settings
        assert turn.maven_build is True


async def test_first_warmup_turn_gets_java_home_from_the_pom(
    tmp_path: Path, temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.sandbox import buildenv

    jdk = tmp_path / "jdk-17" / "Contents" / "Home"
    jdk.mkdir(parents=True)
    asked: list[int | None] = []

    def _fake_java_home(release: int | None) -> Path | None:
        asked.append(release)
        return jdk if release == 17 else None

    monkeypatch.setattr(buildenv, "_java_home", _fake_java_home)
    remote = _init_maven_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = RecordingRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    assert runner.stages[0] == "discoverer"
    warmup_turn = runner.turns[0]
    assert warmup_turn.java_home == jdk
    assert 17 in asked
    assert "JAVA_HOME" in runner.payloads[0]["sandbox_protocol"]


async def test_implement_turnlog_records_deps_root(tmp_path: Path, temp_home: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _run(
        settings, _state(remote), RecordingRunner(worktree=_session_worktree(settings, remote))
    )
    rows = [r for r in _turn_rows(settings)]
    assert rows
    for row in rows:
        sandbox = row["sandbox"]
        assert "sandbox" not in row["attributes"]
        assert sandbox["deps_root"] == str(settings.deps_dir / workspace.repo_name(remote))
        assert sandbox["maven_settings"] is False


async def test_child_payloads_carry_base_sha_and_no_parent_computed_diff(tmp_path: Path) -> None:
    # The child works out the change itself with git against the pinned base_sha (its session is an
    # isolated clone), so the parent ships base_sha — never a pre-computed diff.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)

    manifest = state.get_manifest(settings.state_db, "task-5")
    assert manifest is not None and manifest.base_sha
    by_stage = {p["stage"]: p for p in runner.payloads}
    for stage in ("test_author", "implementer", "reviewer"):
        payload = by_stage[stage]
        assert payload.get("base_sha") == manifest.base_sha, stage
        assert "diff" not in payload, stage
        assert "inline_diff_max_tokens" not in payload, stage


async def test_implement_rows_carry_cache_and_token_metrics(tmp_path: Path) -> None:
    class CacheMetricsRunner(FakeRunner):
        def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
            res = super().run(turn, payload, scratch=scratch)
            res.metrics = {
                **(res.metrics or {}),
                "input_tokens": 900,
                "output_tokens": 100,
                "cache_hit_ratio": 0.75,
                "cache_read_tokens": 675,
                "cache_write_tokens": 120,
            }
            return res

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    await _run(settings, _state(remote), CacheMetricsRunner(worktree=wt))

    rows = [r for r in _turn_rows(settings)]
    assert rows
    for row in rows:
        # Token counts are concrete columns now; only the derived ratio stays in attributes.
        assert row["input_tokens"] == 900
        assert row["output_tokens"] == 100
        assert row["cache_read_tokens"] == 675
        assert row["cache_write_tokens"] == 120
        attrs = row["attributes"]
        assert attrs["cache_hit_ratio"] == 0.75
        for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
            assert key not in attrs


# --- tool-call scope ------------------------------------------------------------------------------


async def test_implement_stage_turns_are_children_of_the_tool_call(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    _result, tool_uuid = await _run_in_call(settings, _state(remote), runner)

    rows = _turn_rows(settings)
    assert rows
    stages = {r["attributes"].get("stage") for r in rows}
    assert {"discoverer", "test_author", "implementer", "reviewer"} <= stages
    for row in rows:
        assert row["tool_uuid"] == tool_uuid
        assert row["model"]
        assert row["requests"] == 5
        assert row["tool_calls"] == 4
        assert row["total_tokens"] == 1000
        assert row["input_tokens"] == 600
        assert row["output_tokens"] == 400
        assert "messages" not in row["attributes"]
        assert "warmup_skipped" not in row["attributes"]  # a normal run never carries the flag
    # The tool-call's own row exists with the matching uuid and joins its turns.
    tools = [r for r in recent_tools(settings.toollog_db) if r["tool_uuid"] == tool_uuid]
    assert len(tools) == 1 and tools[0]["tool"] == "centaur_implement"
    joined = toollog.turns_for(settings.toollog_db, [tool_uuid])
    assert len(joined) == len(rows)
    assert {t["tool"] for t in joined} == {"centaur_implement"}
    # Messages land in messagelog.
    assert toollog.turns_with_messages(settings.toollog_db, [tool_uuid], retention_days=14) == {
        r["turn_uuid"] for r in rows
    }


async def test_skipped_warmup_flags_the_turn_that_runs(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    _first, first_uuid = await _run_in_call(settings, _state(remote), FakeRunner(worktree=wt))
    second_runner = FakeRunner(worktree=wt)
    _second, second_uuid = await _run_in_call(
        settings, _state(remote, context="address verify finding"), second_runner
    )
    assert "discoverer" not in second_runner.stages

    rows = _turn_rows(settings)
    first_rows = [r for r in rows if r["tool_uuid"] == first_uuid]
    second_rows = [r for r in rows if r["tool_uuid"] == second_uuid]
    # The rerun wrote exactly one row per turn that actually ran: no extra/skipped warmup row.
    assert len(second_rows) == len(second_runner.stages)
    assert not any(r["status"] == "skipped" for r in rows)
    assert not any(r["attributes"].get("stage") == "discoverer" for r in second_rows)
    # A turn that runs carries warmup_skipped: true.
    flagged = [r for r in second_rows if r["attributes"].get("warmup_skipped") is True]
    assert flagged
    # The normal (first) run carries no flag.
    assert not any("warmup_skipped" in r["attributes"] for r in first_rows)


# --- reasoning effort in every implement-stage payload -------------------------------------------


def _effort_settings(
    tmp_path: Path,
    *,
    default: str | None = None,
    model: str | None = None,
    reasoning: Any = None,
    reviewer: ModelConfig | None = None,
    **impl: Any,
) -> Settings:
    # model/reasoning here are the [implement.defaults] overrides (the tool-level model/effort for
    # every stage); ``reviewer`` is the per-agent [implement.reviewer] override.
    defaults = ModelConfig(model=model, reasoning=reasoning)
    kwargs: dict[str, Any] = {"max_review_loops": 2, "defaults": defaults, **impl}
    if reviewer is not None:
        kwargs["reviewer"] = reviewer
    server = ServerSettings(
        llm=LLMConfig(default_reasoning=default),
        implement=ImplementConfig(**kwargs),
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


async def test_implement_payloads_carry_the_impl_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    # The tool-level [implement].reasoning is the default for every stage.
    settings = _effort_settings(tmp_path, default="low", reasoning="high")
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    assert runner.payloads
    for payload in runner.payloads:
        assert payload["model"]["thinking"] == "high", payload.get("stage")


async def test_each_stage_carries_the_tool_default_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every stage's payload uses the [implement.defaults].model (no per-agent override set). The
    # built-in reviewer override (sonnet) is replaced here by the defaults model, so all stages
    # match.
    remote = _init_origin(tmp_path / "origin")
    settings = _effort_settings(
        tmp_path, model="anthropic:impl-opus", reviewer=ModelConfig(model="anthropic:impl-opus")
    )
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    assert runner.payloads
    by_stage = {p["stage"]: p for p in runner.payloads}
    assert set(by_stage) >= {"discoverer", "test_author", "implementer", "reviewer"}
    for stage, payload in by_stage.items():
        assert payload["model"]["model_id"] == "anthropic:impl-opus", stage


async def test_reviewer_stage_resolves_to_sonnet_by_default_others_opus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The deliberate opus->sonnet change: with NO overrides, the reviewer stage's payload runs the
    # cheaper sonnet while the coder stages run opus (the built-in [implement] defaults).
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    by_stage = {p["stage"]: p for p in runner.payloads}
    assert by_stage["reviewer"]["model"]["model_id"] == "anthropic:claude-sonnet-5-5"
    for stage in ("discoverer", "test_author", "implementer"):
        assert by_stage[stage]["model"]["model_id"] == "anthropic:claude-opus-5-5", stage


async def test_per_stage_model_override_is_honoured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A [implement.reviewer].model distinct from [implement.defaults].model is used ONLY by the
    # reviewer stage; discoverer/test_author/implementer keep the tool default.
    remote = _init_origin(tmp_path / "origin")
    settings = _effort_settings(
        tmp_path, model="anthropic:impl-opus", reviewer=ModelConfig(model="anthropic:review-sonnet")
    )
    assert settings.agent_model("implement.reviewer") == "anthropic:review-sonnet"
    assert settings.agent_model("implement.implementer") == "anthropic:impl-opus"
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    by_stage = {p["stage"]: p for p in runner.payloads}
    assert by_stage["reviewer"]["model"]["model_id"] == "anthropic:review-sonnet"
    for stage in ("discoverer", "test_author", "implementer"):
        assert by_stage[stage]["model"]["model_id"] == "anthropic:impl-opus", stage
    # The turnlog rows record the resolved per-stage model too.
    rows = {r["attributes"]["stage"]: r for r in _turn_rows(settings)}
    assert rows["reviewer"]["model"] == "anthropic:review-sonnet"
    assert rows["reviewer"]["attributes"]["model_id"] == "anthropic:review-sonnet"
    assert rows["implementer"]["model"] == "anthropic:impl-opus"


async def test_per_stage_reasoning_inherits_tool_and_llm_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    # reviewer overrides effort; the rest inherit [implement.defaults].reasoning, which itself beats
    # the llm default.
    settings = _effort_settings(
        tmp_path, default="low", reasoning="medium", reviewer=ModelConfig(reasoning="high")
    )
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    by_stage = {p["stage"]: p for p in runner.payloads}
    assert by_stage["reviewer"]["model"]["thinking"] == "high"
    for stage in ("discoverer", "test_author", "implementer"):
        assert by_stage[stage]["model"]["thinking"] == "medium", stage


async def test_implement_payloads_inherit_the_llm_default_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _effort_settings(tmp_path, default="medium")
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    for payload in runner.payloads:
        assert payload["model"]["thinking"] == "medium", payload.get("stage")


async def test_implement_payload_effort_is_none_by_default(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    assert runner.payloads
    for payload in runner.payloads:
        assert "thinking" in payload["model"], payload.get("stage")
        assert payload["model"]["thinking"] is None


async def test_implement_effort_is_sent_unfiltered_as_thinking(tmp_path: Path) -> None:
    # No runtime supported_effort() drop: the configured effort is the generic thinking setting.
    remote = _init_origin(tmp_path / "origin")
    settings = _effort_settings(tmp_path, reasoning="max", reviewer=ModelConfig(reasoning="none"))
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    result = await _run(settings, _state(remote), runner)
    assert result.status == "ok"
    for payload in runner.payloads:
        expected = "none" if payload["stage"] == "reviewer" else "max"
        assert payload["model"]["thinking"] == expected, payload["stage"]


# --- turn telemetry goes through toollog.record_turn_safe -----------------------------------------


async def test_implement_turns_are_written_by_record_turn_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _turn_spy import spy_record_turn_safe

    calls = spy_record_turn_safe(monkeypatch)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run_in_call(settings, _state(remote), runner)

    rows = _turn_rows(settings)
    assert len(calls) == len(rows) == len(runner.stages)  # one helper call -> one row per turn
    for call in calls:
        attrs = call["attributes"]
        assert attrs["stage"] in {"discoverer", "test_author", "implementer", "reviewer"}
        assert attrs["task_id"] == "task-5"
        assert attrs["target_repo"] == remote
        assert attrs["repo_key"]
        assert call["sandbox"] is not None
        assert call["retention_days"] == settings.toollog.message_retention_days
    # _turn_rows is newest first; the spy log is chronological.
    assert [c["attributes"]["stage"] for c in calls] == [
        r["attributes"]["stage"] for r in reversed(rows)
    ]


async def test_implement_sandbox_assembly_error_is_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise RuntimeError("sandbox facts broke")

    monkeypatch.setattr(toollog, "sandbox_attributes", boom)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    result, _ = await _run_in_call(settings, _state(remote), runner)
    assert result.status  # the workflow still returned normally
    assert _turn_rows(settings) == []  # every turn's telemetry was dropped, best-effort


async def test_warmup_skip_reason_swap_runs_even_when_telemetry_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    await _run_in_call(settings, _state(remote), FakeRunner(worktree=wt))

    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("telemetry down")

    # Break the record builder the helper calls inside its guard (and the DB write): telemetry is
    # lost, but the state swap happens outside that guard and so still runs.
    monkeypatch.setattr(toollog, "new_turn_record", boom)
    monkeypatch.setattr(toollog, "record_turn", boom)
    state = _state(remote, context="again")
    await _run_in_call(settings, state, FakeRunner(worktree=wt))
    # The skipped warmup's reason was consumed by the first recorded turn, telemetry or not.
    assert state.warmup_skip_reason == ""


async def test_warmup_skip_reason_is_recorded_via_the_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _turn_spy import spy_record_turn_safe

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    await _run_in_call(settings, _state(remote), FakeRunner(worktree=wt))
    calls = spy_record_turn_safe(monkeypatch)
    state = _state(remote, context="again")
    await _run_in_call(settings, state, FakeRunner(worktree=wt))
    assert state.warmup_skip_reason == ""
    first = calls[0]["attributes"]
    assert first["warmup_skipped"] is True
    assert first["skip_reason"] == "session_reused"
    assert all(not c["attributes"].get("warmup_skipped") for c in calls[1:])


def _assert_retry_budget(payload: dict[str, Any], rc: Any) -> None:
    """The turn payload's ``model`` dict carries the resolved transient-retry policy + timeout."""
    model = payload["model"]
    assert model["model_attempts"] == rc.model_attempts
    assert model["model_backoff_seconds"] == rc.model_backoff_seconds
    assert model["timeout_seconds"] == rc.timeout_seconds


async def test_implement_payloads_carry_the_model_retry_policy(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    by_stage = {p["stage"]: p for p in runner.payloads}
    assert set(by_stage) >= {"discoverer", "test_author", "implementer", "reviewer"}
    for stage in ("discoverer", "test_author", "implementer", "reviewer"):
        rc = settings.resolved_model_config(cast("Any", f"implement.{stage}"))
        _assert_retry_budget(by_stage[stage], rc)


# ---------------------------------------------------------------------------------------
# Clone-based context_repos: the discoverer reads shallow read-only checkouts
# ---------------------------------------------------------------------------------------


def _context_origin(path: Path, files: dict[str, str]) -> str:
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


async def test_discoverer_gets_context_checkouts_as_extra_read_roots(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    brain = _context_origin(tmp_path / "brain", {"NOTES.md": "handbook notes\n"})
    settings = _settings(tmp_path, context_repos=[brain])
    session = _session_worktree(settings, remote)
    runner = RecordingRunner(worktree=session)
    await _run(settings, _state(remote), runner)

    by_stage = dict(zip(runner.stages, runner.turns, strict=True))
    discover = by_stage["discoverer"]
    assert discover.read_roots[0] == session
    assert len(discover.read_roots) == 2
    ctx_path = Path(discover.read_roots[1])
    assert ctx_path not in discover.write_roots  # read-only
    assert discover.target_worktree == session
    payload = runner.payloads[runner.stages.index("discoverer")]
    assert payload["context_repos"] == [{"repo": brain, "path": str(ctx_path)}]
    # Only the discoverer is grounded on context repos.
    for stage, turn in by_stage.items():
        if stage != "discoverer":
            assert turn.read_roots == (session,), stage
    for stage, payload in zip(runner.stages, runner.payloads, strict=True):
        if stage != "discoverer":
            assert not payload.get("context_repos"), stage
    # The checkout is removed once the discover stage is done.
    assert not ctx_path.exists()


async def test_discoverer_context_checkout_is_a_shallow_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    brain = _context_origin(tmp_path / "brain", {"NOTES.md": "handbook notes\n"})
    settings = _settings(tmp_path, context_repos=[brain])
    real_create = workspace.create_worktree
    seen: list[tuple[str, dict[str, Any]]] = []

    def create(remote_url: str, **kwargs: Any) -> Any:
        seen.append((remote_url, kwargs))
        return real_create(remote_url, **kwargs)

    monkeypatch.setattr(workspace, "create_worktree", create)
    runner = FakeRunner(worktree=_session_worktree(settings, remote))
    await _run(settings, _state(remote), runner)
    context_calls = [(r, k) for r, k in seen if r == brain]
    assert len(context_calls) == 1
    assert context_calls[0][1].get("shallow") is True


async def test_failed_context_clone_does_not_fail_discover(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    remote = _init_origin(tmp_path / "origin")
    good = _context_origin(tmp_path / "good", {"README.md": "good\n"})
    bad = str(tmp_path / "missing-repo")
    settings = _settings(tmp_path, context_repos=[bad, good])
    session = _session_worktree(settings, remote)
    runner = RecordingRunner(worktree=session)
    with caplog.at_level("WARNING"):
        result = await _run(settings, _state(remote), runner)
    assert result.status != "error"
    discover = runner.turns[runner.stages.index("discoverer")]
    assert len(discover.read_roots) == 2
    payload = runner.payloads[runner.stages.index("discoverer")]
    assert [e["repo"] for e in payload["context_repos"]] == [good]
    assert any(bad in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


async def test_discoverer_without_context_repos_has_no_extra_roots(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = _session_worktree(settings, remote)
    runner = RecordingRunner(worktree=session)
    await _run(settings, _state(remote), runner)
    discover = runner.turns[runner.stages.index("discoverer")]
    assert discover.read_roots == (session,)
    payload = runner.payloads[runner.stages.index("discoverer")]
    assert not payload.get("context_repos")


async def test_a_stray_child_commit_is_replaced_by_the_host_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The model runs `git commit` itself in the implementer turn. The parent undoes it after the
    # turn (content kept) and finalize commits the change as the host: one commit on the base,
    # never the sandbox identity, and the run reports that it committed. The host identity comes
    # from a test-owned global config, so the result does not depend on who runs the test (inside
    # a centaur sandbox, HOME's own identity is the sandbox one).
    gitconfig = tmp_path / "host.gitconfig"
    gitconfig.write_text("[user]\n\tname = Host Operator\n\temail = host@example.com\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(var, raising=False)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    runner = FakeRunner(worktree=wt, commits_in=frozenset({"implementer"}))
    result = await _run(settings, _state(remote), runner)

    assert result.committed is True
    assert _git_log(wt, "%s") == "feat: add widget"
    assert _git_log(wt, "%ae") == "host@example.com"
    assert _git_log(wt, "%ae") == _git_log(wt, "%ce")
    base = state.get_manifest(settings.state_db, "task-5")
    assert base is not None
    commits = subprocess.run(
        ["git", "rev-list", "--count", f"{base.base_sha}..HEAD"],
        cwd=wt,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert commits == "1"
    assert (wt / "widget.py").read_text() == "print('x')\n"

    implementer = [r for r in _turn_rows(settings) if r["attributes"]["stage"] == "implementer"]
    assert implementer[0]["attributes"]["stray_commits"] == 1


async def test_turns_without_a_stray_commit_record_none(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    wt = _session_worktree(settings, remote)
    await _run(settings, _state(remote), FakeRunner(worktree=wt))
    for row in _turn_rows(settings):
        assert "stray_commits" not in row["attributes"]


_NPM_SECRET = "npm-HOST-SECRET-7f3a"
_PIP_SECRET = "pip-HOST-SECRET-91bc"
_MVN_SECRET = "mvn-HOST-SECRET-4d2e"

_HOST_SECRET_SETTINGS = f"""<settings xmlns="http://maven.apache.org/SETTINGS/1.0.0">
  <servers>
    <server><id>corp</id><username>deploy</username><password>{_MVN_SECRET}</password></server>
  </servers>
  <mirrors>
    <mirror><id>corp</id><mirrorOf>*</mirrorOf>
      <url>https://repo.example.com/repository/public</url></mirror>
  </mirrors>
</settings>
"""


async def test_no_host_build_credential_reaches_the_toollog_or_turnlog(
    tmp_path: Path, temp_home: Path
) -> None:
    (temp_home / ".npmrc").write_text(f"//reg.example/npm/group/:_authToken={_NPM_SECRET}\n")
    (temp_home / ".config" / "pip").mkdir(parents=True)
    (temp_home / ".config" / "pip" / "pip.conf").write_text(
        f"[global]\nindex-url = https://u:{_PIP_SECRET}@nx.example/repository/pypi/simple\n"
    )
    (temp_home / ".m2").mkdir()
    (temp_home / ".m2" / "settings.xml").write_text(_HOST_SECRET_SETTINGS)
    remote = _context_origin(
        tmp_path / "origin",
        {
            "package.json": "{}\n",
            "pyproject.toml": "[project]\nname = 'x'\n",
            "pom.xml": _POM_RELEASE_17,
        },
    )
    settings = _settings(tmp_path)
    runner = RecordingRunner(worktree=_session_worktree(settings, remote))
    result, _uuid = await _run_in_call(settings, _state(remote), runner)
    assert result.status == "ok"
    # The turns did run in all three ecosystems, so the host configs were in play.
    assert {eco for eco, _path in runner.turns[0].host_configs} == {"npm", "pip"}
    assert runner.turns[0].maven_build is True

    from sqlalchemy import select

    engine = toollog.open_db(settings.toollog_db)
    with engine.connect() as conn:
        rows = [
            repr(dict(r))
            for table in (toollog.toollog, toollog.turnlog, toollog.messagelog)
            for r in conn.execute(select(table)).mappings()
        ]
    assert rows
    for secret in (_NPM_SECRET, _PIP_SECRET, _MVN_SECRET):
        assert not any(secret in row for row in rows), secret
        assert not any(secret in repr(payload) for payload in runner.payloads), secret
