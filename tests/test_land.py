from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from centaur import plans, state, workspace
from centaur.agents.verify.types import CriterionVerdict, VerifyCheck, VerifyResult
from centaur.config import ImplementConfig, LLMConfig, ServerSettings, Settings
from centaur.workflows.land import LandDeps, LandError, LandInputs, run_land

try:
    from _toollog_read import recent_tools
    from centaur import toollog
except (
    ImportError
):  # pre-implementation guard: fail per-test, not at collection. Drop once shipped.
    toollog = None  # type: ignore[assignment]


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


def _settings(tmp_path: Path) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        implement=ImplementConfig(),
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


@pytest.fixture(autouse=True)
def _host_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The operator's identity in host GLOBAL config (session-local config is templated)."""
    gitconfig = tmp_path / "host.gitconfig"
    gitconfig.write_text("[user]\n\tname = Host Operator\n\temail = host@example.com\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))


@pytest.fixture(autouse=True)
def _fake_gh(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub open_pull_request (needs gh + a real GitHub remote); record its arguments."""
    calls: dict[str, Any] = {}

    def fake_open_pr(
        mirror: Path,
        *,
        head: str,
        title: str,
        body: str,
        base: str,
        target: workspace.PrTarget | None = None,
        identity: workspace.Identity | None = None,
    ) -> str:
        calls["mirror"] = mirror
        calls["head"] = head
        calls["title"] = title
        calls["body"] = body
        calls["base"] = base
        calls["target"] = target
        calls["identity"] = identity
        return "https://github.com/acme/foo/pull/42"

    def no_real_gh(*args: str, cwd: Path | None = None, identity: Any = None) -> str:
        # No network in tests: any gh call that is not stubbed reads as a gh error.
        raise workspace.GitError(f"gh disabled in tests: {args}")

    monkeypatch.setattr(workspace, "_gh", no_real_gh)
    monkeypatch.setattr(workspace, "open_pull_request", fake_open_pr)
    return calls


async def _seed_session_with_change(settings: Settings, remote: str) -> workspace.WorkSession:
    """Open a session and leave a committed change on its branch (as implement would)."""
    session = workspace.open_work_session(
        remote,
        "task-1",
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        gitdirs_dir=settings.gitdirs_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    (session.worktree.path / "widget.py").write_text("print('x')\n")
    workspace.commit_all(session.worktree, "feat: add widget")
    return session


async def _run_land(settings: Settings, remote: str, task_id: str = "task-1") -> Any:
    """Run the land flow on the task's work session, opened here as ``@requires`` would."""
    session = workspace.open_work_session(
        remote,
        task_id,
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        gitdirs_dir=settings.gitdirs_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    return await run_land(
        LandInputs(target_repo=remote, task_id=task_id), session, LandDeps(settings=settings)
    )


def _seed_verify_row(settings: Settings, task_id: str, verdict: VerifyResult) -> None:
    """Record an ok ``centaur_verify`` toollog row as the verify tool would (verdict projected)."""
    call = toollog.ToolCall(
        tool_uuid="verify-1",
        tool="centaur_verify",
        created_at="2026-11-19T00:00:00+00:00",
        timer=toollog.TurnTimer(),
        manifest_id=task_id,
        status="ok",
        result={"verdict": verdict.verdict, "verify_result": verdict.model_dump()},
        attributes={"task_id": task_id},
    )
    assert toollog.record_tool(settings.toollog_db, call)


async def test_land_pr_body_carries_parseable_authorship_marker(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    # The PR body ends with an HTML-comment marker wrapping a JSON payload: invisible in rendered
    # Markdown, but downstream tooling can detect + parse a centaur-authored PR.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)
    await _run_land(settings, remote)

    body = _fake_gh["body"]
    m = re.search(r"<!-- centaur:authorship (\{.*?\}) -->", body)
    assert m, f"no authorship marker in PR body:\n{body}"
    data = json.loads(m.group(1))
    assert data["authored_by"] == "centaur"


async def test_land_pushes_opens_pr_and_removes_session(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)

    result = await _run_land(settings, remote)
    assert result.status == "ok"
    assert result.branch == "task-1"
    assert result.pull_request_url == "https://github.com/acme/foo/pull/42"
    assert _fake_gh["base"] == "main"

    # land is the pusher: the branch now exists on the remote.
    mirror = settings.repos_dir / workspace.repo_name(remote)
    assert workspace.remote_branch_exists(mirror, "task-1")

    # The local checkout is torn down; the pushed branch (above) and the manifest row both survive.
    assert not session.worktree.path.exists()
    assert state.get_manifest(settings.state_db, "task-1") is not None


async def test_land_hands_off_session_to_mirror_then_origin(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    # Session -> mirror (private ref) -> origin, then the PR is opened from the mirror with --head.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)
    session_head = _rev(session.worktree.path, "HEAD")
    mirror = session.worktree.mirror

    result = await _run_land(settings, remote)
    assert result.pushed_sha == session_head
    assert _rev(remote, "refs/heads/task-1") == session_head
    # The PR is opened from the parent-owned mirror, naming the session branch explicitly.
    assert Path(_fake_gh["mirror"]) == mirror
    assert _fake_gh["head"] == "task-1"
    # The private handoff ref is removed from the mirror afterwards.
    refs = subprocess.run(
        ["git", "for-each-ref", "refs/centaur/"],
        cwd=mirror,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert refs == ""
    assert not session.worktree.path.exists()


@pytest.mark.parametrize("change", ["dirty", "commit", "detach"])
async def test_land_retains_the_session_if_it_changes_during_pr_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)
    wt = session.worktree
    pushed = _rev(wt.path, "HEAD")
    extra = wt.path / "extra.txt"

    def open_pr(*args: Any, **kwargs: Any) -> str:
        if change == "detach":
            subprocess.run(["git", "switch", "--detach"], cwd=wt.path, check=True)
        else:
            extra.write_text("keep me")
            if change == "commit":
                workspace.commit_all(wt, "additional change")
        return "https://github.com/acme/foo/pull/42"

    monkeypatch.setattr(workspace, "open_pull_request", open_pr)
    with pytest.raises(LandError, match=pushed):
        await _run_land(settings, remote)
    assert _rev(remote, "refs/heads/task-1") == pushed
    assert wt.path.is_dir() and wt.git_dir is not None and wt.git_dir.is_dir()
    if change != "detach":
        assert extra.read_text() == "keep me"
    if change == "commit":
        assert _rev(wt.path, "HEAD") != pushed


async def test_land_refuses_cross_host_override_before_commit_or_push(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)
    target = "https://first.invalid/fork/repo"
    session.manifest = session.manifest.model_copy(
        update={"target_repo": target, "pr_base_repo": "https://second.invalid/parent/repo"}
    )
    wt = session.worktree
    before = _rev(wt.path, "HEAD")
    extra = wt.path / "extra.txt"
    extra.write_text("keep me")
    with pytest.raises(ValueError, match="pr_base_repo"):
        await run_land(
            LandInputs(target_repo=target, task_id="task-1"), session, LandDeps(settings)
        )
    assert not _fake_gh
    assert not workspace.remote_branch_exists(wt.mirror, "task-1")
    assert _rev(wt.path, "HEAD") == before
    assert extra.read_text() == "keep me"


async def test_land_reconstructs_the_pushed_tree_in_a_fresh_state_dir(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)
    result = await _run_land(settings, remote)
    fresh = tmp_path / "fresh"
    rebuilt = workspace.open_work_session(
        remote,
        "task-1",
        repos_dir=fresh / "repos",
        worktrees_dir=fresh / "worktrees",
        gitdirs_dir=fresh / "gitdirs",
        locks_dir=fresh / "locks",
        state_db=fresh / "state" / "state.db",
    )
    assert _rev(rebuilt.worktree.path, "HEAD") == result.pushed_sha
    assert (rebuilt.worktree.path / "widget.py").read_text() == "print('x')\n"
    # Reconstruction produces the parent-owned layout directly: the worktree .git is a gitfile.
    assert (rebuilt.worktree.path / ".git").is_file()
    assert rebuilt.worktree.git_dir == workspace.session_git_dir(
        fresh / "gitdirs", workspace.repo_name(remote), "task-1"
    )


async def test_land_tears_down_session_when_pr_already_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The follow-up land after a PR review fix: a PR is already open for the branch, so
    # open_pull_request resolves the existing URL (idempotent) instead of raising. land must still
    # succeed AND tear the local session down — the previous bug raised here and leaked the session.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)

    def existing_pr(mirror: Path, *, head: str, title: str, body: str, base: str, **_: str) -> str:
        return "https://github.com/acme/foo/pull/13"  # as if gh said "already exists"

    monkeypatch.setattr(workspace, "open_pull_request", existing_pr)

    result = await _run_land(settings, remote)
    assert result.status == "ok"
    assert result.pull_request_url == "https://github.com/acme/foo/pull/13"
    # Local checkout is torn down (no leak); the pushed branch + durable manifest row survive.
    assert not session.worktree.path.exists()
    assert state.get_manifest(settings.state_db, "task-1") is not None
    mirror = settings.repos_dir / workspace.repo_name(remote)
    assert workspace.remote_branch_exists(mirror, "task-1")


async def test_land_commits_outstanding_dirty_change(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    # implement may leave dirty (uncommitted) state; land commits it before pushing.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = workspace.open_work_session(
        remote,
        "task-1",
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        gitdirs_dir=settings.gitdirs_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    (session.worktree.path / "widget.py").write_text("print('x')\n")  # dirty, uncommitted

    result = await _run_land(settings, remote)
    assert result.committed is True
    assert result.status == "ok"
    assert result.pushed_sha == _rev(remote, "refs/heads/task-1")


async def test_land_without_a_change_errors(tmp_path: Path, _fake_gh: dict[str, Any]) -> None:
    # Nothing implemented: landing an empty session is refused.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    workspace.open_work_session(
        remote,
        "task-1",
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        gitdirs_dir=settings.gitdirs_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    with pytest.raises(LandError, match="nothing to land"):
        await _run_land(settings, remote)


async def test_land_does_not_require_verify_but_surfaces_it(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    from centaur.requirements import AcceptanceCriterion

    # verify is not a prerequisite; a recorded verdict is surfaced in the PR body but never gates.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)
    # The verdict is a PROJECTION: land reads the latest ok centaur_verify toollog row's result,
    # NOT a stored manifest field. Seed one as the verify tool would have.
    verdict = VerifyResult(
        verdict="fail",
        summary="a check failed",
        criteria=[AcceptanceCriterion(name="AC-1", description="builds")],
        criteria_met=[
            CriterionVerdict(
                criterion=AcceptanceCriterion(name="AC-1", description="builds"), met=False
            )
        ],
        checks=[VerifyCheck(command="make test", passed=False)],
    )
    _seed_verify_row(settings, "task-1", verdict)

    # Even with a FAILING verify verdict, land proceeds (the operator decided to land).
    result = await _run_land(settings, remote)
    assert result.status == "ok"
    assert result.verify_verdict == "fail"
    body = _fake_gh["body"]
    assert "Verification" in body
    assert "fail" in body
    # The reworked verify block: a bold verdict label and a bold Checks label with a FAIL marker.
    assert "### Verification\n\n**Verdict:** FAIL — a check failed" in body
    assert "**Checks**\n\n- `make test`: FAIL" in body
    assert "- [ ] AC-1: builds" in body


async def test_land_pr_body_cites_each_ac_by_name_and_description(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    from centaur.requirements import AcceptanceCriterion

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)
    ac1 = AcceptanceCriterion(name="AC-1", description="widget renders")
    ac2 = AcceptanceCriterion(name="AC-2", description="widget retries on failure")
    verdict = VerifyResult(
        verdict="fail",
        summary="one criterion unmet",
        criteria=[ac1, ac2],
        criteria_met=[
            CriterionVerdict(criterion=ac1, met=True, evidence="test_widget passed"),
            CriterionVerdict(criterion=ac2, met=False, evidence=""),
        ],
        checks=[VerifyCheck(command="make test", passed=True)],
    )
    _seed_verify_row(settings, "task-1", verdict)
    await _run_land(settings, remote)
    body = _fake_gh["body"]
    assert "- [x] AC-1: widget renders" in body
    assert "- [ ] AC-2: widget retries on failure" in body


async def test_land_uses_plan_title_for_the_pr(tmp_path: Path, _fake_gh: dict[str, Any]) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            content=plans.PlanContent(
                role="feat",
                title="add widget",
                executive_summary="Adds a widget.",
                details="d",
                tests_required=True,
                test_plan=["widget renders", "widget handles empty input"],
            ),
        ),
    )
    await _seed_session_with_change(settings, remote)

    await _run_land(settings, remote)
    assert _fake_gh["title"] == "feat: add widget"
    body = _fake_gh["body"]
    # The Summary heading leads, with a blank line before the executive-summary body.
    assert body.startswith("### Summary\n\nAdds a widget.")
    assert "Adds a widget." in body
    # The Tests section renders the plan's test_plan as a bullet list.
    assert "### Tests\n\nBehaviours covered by tests:" in body
    assert "- widget renders" in body
    assert "- widget handles empty input" in body


async def test_land_tests_section_handles_no_tests_required(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    # A plan that opts out of tests renders the "no tests required" branch, not an empty section.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            content=plans.PlanContent(
                role="docs",
                title="tweak docs",
                executive_summary="Doc tweak.",
                details="d",
                tests_required=False,
            ),
        ),
    )
    await _seed_session_with_change(settings, remote)

    await _run_land(settings, remote)
    body = _fake_gh["body"]
    assert "### Tests\n\n_No automated tests required for this change._" in body


def _land_tool(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The ``centaur_land`` MCP tool, pointed at ``settings``."""
    from centaur.tools import land as land_tool

    monkeypatch.setattr(land_tool, "load_settings", lambda: settings)
    return land_tool.centaur_land


def _tool_rows(settings: Settings) -> list[dict[str, Any]]:
    return [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_land"]


def _turn_count(settings: Settings) -> int:
    from sqlalchemy import func, select

    if not settings.toollog_db.exists():
        return 0
    engine = toollog.open_db(settings.toollog_db)
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(toollog.turnlog)).scalar() or 0)


def _rev(repo: str | Path, ref: str) -> str:
    return subprocess.run(
        ["git", "rev-parse", ref], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


async def test_land_tool_writes_one_tool_row_and_no_turns(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)
    base_sha = session.manifest.base_sha
    assert base_sha

    payload = await _land_tool(settings, monkeypatch)(task_id="task-1")
    pushed = _rev(remote, "task-1")  # the remote branch head after the push
    assert pushed != base_sha
    assert payload["pushed_sha"] == pushed

    rows = _tool_rows(settings)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "ok"
    # The tool's returned payload is the row's result: PR url + pushed sha live there.
    assert row["result"] == payload
    assert row["result"]["pull_request_url"] == payload["pull_request_url"]
    assert row["result"]["pushed_sha"] == pushed
    attrs = row["attributes"]
    assert attrs["base_sha"] == base_sha
    assert attrs["task_id"] == "task-1"
    assert attrs["repo_key"] == workspace.repo_name(remote)
    # land is parent-only: no agent turn, so no turnlog rows.
    assert _turn_count(settings) == 0
    # The durable manifest row survives teardown (identity + the base_sha pin).
    assert state.get_manifest(settings.state_db, "task-1") is not None


async def test_land_tool_failure_records_error_row(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = workspace.open_work_session(
        remote,
        "task-1",
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        gitdirs_dir=settings.gitdirs_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    base_sha = session.manifest.base_sha
    with pytest.raises(LandError):
        await _land_tool(settings, monkeypatch)(task_id="task-1")
    rows = _tool_rows(settings)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert "LandError" in rows[0]["attributes"]["error"]
    assert rows[0]["attributes"]["base_sha"] == base_sha
    assert rows[0]["attributes"]["repo_key"] == workspace.repo_name(remote)
    assert _turn_count(settings) == 0


async def test_land_tool_recording_failure_never_fails_land(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)

    def boom(*_a: object, **_k: object) -> bool:
        raise RuntimeError("db down")

    monkeypatch.setattr(toollog, "record_tool", boom)
    payload = await _land_tool(settings, monkeypatch)(task_id="task-1")
    assert payload["status"] == "ok"


async def test_land_commit_stays_title_only(tmp_path: Path, _fake_gh: dict[str, Any]) -> None:
    # land commits outstanding dirty state with the plan-derived title and NO body.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = workspace.open_work_session(
        remote,
        "task-1",
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        gitdirs_dir=settings.gitdirs_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    (session.worktree.path / "widget.py").write_text("print('x')\n")  # dirty, uncommitted
    result = await _run_land(settings, remote)
    assert result.committed is True

    def log(fmt: str) -> str:
        return subprocess.run(
            ["git", "log", "-1", f"--format={fmt}", "task-1"],
            cwd=remote,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    assert log("%s") == _fake_gh["title"]
    assert log("%b") == ""
    # Authored and committed wholly as the host operator: author matches committer, with no
    # centaur author override applied.
    assert log("%an") == log("%cn")
    assert log("%ae") == log("%ce")
    assert log("%an") != "centaur"


# --- fork inference -> upstream PR ---------------------------------------------------------------

PARENT_REMOTE = "git@github.com:upstream-org/foo.git"
OVERRIDE = "git@github.com:other-org/foo.git"


def _fork_target() -> workspace.PrTarget:
    return workspace.PrTarget(
        repo="github.com/upstream-org/foo", owner="forker", parent_remote=PARENT_REMOTE
    )


def _stub_resolve(
    monkeypatch: pytest.MonkeyPatch, target: workspace.PrTarget
) -> list[tuple[str, str]]:
    """Stub fork detection (``gh repo view``) with a fixed result; record its arguments."""
    seen: list[tuple[str, str]] = []

    def fake_resolve(
        target_repo: str, *, override: str = "", identity: Any = None
    ) -> workspace.PrTarget:
        seen.append((target_repo, override))
        return target

    monkeypatch.setattr(workspace, "resolve_pr_target", fake_resolve)
    return seen


async def test_land_non_fork_opens_the_pr_within_origin(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _stub_resolve(monkeypatch, workspace.PrTarget())
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)
    await _run_land(settings, remote)
    assert seen == [(remote, "")]  # detection runs once per land
    assert _fake_gh["target"] == workspace.PrTarget()
    assert _fake_gh["head"] == "task-1"
    assert _fake_gh["base"] == "main"


async def test_land_gh_error_falls_back_to_within_origin(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    # The REAL resolve_pr_target with gh failing (autouse stub): land still succeeds, within origin.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)
    result = await _run_land(settings, remote)
    assert result.status == "ok"
    assert _fake_gh["target"] == workspace.PrTarget()
    assert _fake_gh["head"] == "task-1"
    assert _fake_gh["base"] == "main"


async def test_land_fork_pushes_to_origin_and_targets_the_inferred_parent(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _stub_resolve(monkeypatch, _fork_target())

    def no_parent_probe(_remote: str, **_kw: Any) -> str:
        raise AssertionError("a pinned target_branch must not probe the parent default")

    monkeypatch.setattr(workspace, "remote_default_branch", no_parent_probe)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    state.put_manifest(
        settings.state_db,
        state.Manifest(task_id="task-1", target_repo=remote, target_branch="main"),
    )
    session = await _seed_session_with_change(settings, remote)
    session_head = _rev(session.worktree.path, "HEAD")

    result = await _run_land(settings, remote)
    assert result.status == "ok"
    # Pushed to the fork origin, as today.
    assert _rev(remote, "refs/heads/task-1") == session_head
    assert seen == [(remote, "")]
    assert _fake_gh["target"] == _fork_target()
    assert _fake_gh["head"] == "task-1"  # PrTarget.head() builds owner:branch inside workspace
    assert _fake_gh["base"] == "main"


async def test_land_fork_empty_target_branch_defaults_to_the_parent_default(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_resolve(monkeypatch, _fork_target())
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)

    # open_work_session pins target_branch on every real path; simulate a manifest with no pinned
    # branch reaching _land so the parent-default fallback is exercised.
    real_open = workspace.open_work_session

    def open_unpinned(*a: Any, **kw: Any) -> workspace.WorkSession:
        session = real_open(*a, **kw)
        session.manifest = session.manifest.model_copy(update={"target_branch": ""})
        return session

    probed: list[str] = []

    def parent_default(remote_url: str, **_kw: Any) -> str:
        probed.append(remote_url)
        return "develop"

    def no_origin_default(_mirror: Path) -> str:
        raise AssertionError("a fork PR's base must come from the parent, not the fork mirror")

    monkeypatch.setattr(workspace, "open_work_session", open_unpinned)
    monkeypatch.setattr(workspace, "remote_default_branch", parent_default)
    monkeypatch.setattr(workspace, "default_branch", no_origin_default)

    await _run_land(settings, remote)
    assert probed == [PARENT_REMOTE]
    assert _fake_gh["base"] == "develop"
    assert _fake_gh["target"] == _fork_target()


async def test_land_non_fork_empty_target_branch_uses_the_origin_default(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_resolve(monkeypatch, workspace.PrTarget())
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    await _seed_session_with_change(settings, remote)
    real_open = workspace.open_work_session

    def open_unpinned(*a: Any, **kw: Any) -> workspace.WorkSession:
        session = real_open(*a, **kw)
        session.manifest = session.manifest.model_copy(update={"target_branch": ""})
        return session

    def no_parent_probe(_remote: str, **_kw: Any) -> str:
        raise AssertionError("a within-origin PR must not probe a parent default")

    monkeypatch.setattr(workspace, "open_work_session", open_unpinned)
    monkeypatch.setattr(workspace, "remote_default_branch", no_parent_probe)
    monkeypatch.setattr(workspace, "default_branch", lambda _mirror: "trunk")
    await _run_land(settings, remote)
    assert _fake_gh["base"] == "trunk"


@pytest.mark.parametrize("override", ["origin", OVERRIDE])
async def test_land_passes_the_stored_override_to_resolution(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    # The override recorded at creation survives the real open_work_session (put_manifest keeps it)
    # and reaches resolve_pr_target.
    seen = _stub_resolve(monkeypatch, workspace.PrTarget())
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    state.put_manifest(
        settings.state_db,
        state.Manifest(task_id="task-1", target_repo=remote, pr_base_repo=override),
    )
    await _seed_session_with_change(settings, remote)
    await _run_land(settings, remote)
    assert seen == [(remote, override)]
    stored = state.get_manifest(settings.state_db, "task-1")
    assert stored is not None and stored.pr_base_repo == override


async def test_land_origin_override_stays_within_origin_without_gh_repo_view(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gh_calls: list[tuple[str, ...]] = []

    def recording_gh(*args: str, cwd: Path | None = None, identity: Any = None) -> str:
        gh_calls.append(args)
        raise AssertionError(f"no gh call expected with an origin override: {args}")

    monkeypatch.setattr(workspace, "_gh", recording_gh)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    state.put_manifest(
        settings.state_db,
        state.Manifest(task_id="task-1", target_repo=remote, pr_base_repo="origin"),
    )
    await _seed_session_with_change(settings, remote)
    await _run_land(settings, remote)
    assert gh_calls == []
    assert _fake_gh["target"] == workspace.PrTarget()
    assert _fake_gh["base"] == "main"


# --- untagged commit + PR title / body ------------------------------------------------------------


def _dirty_session(settings: Settings, remote: str, task_id: str) -> workspace.WorkSession:
    session = workspace.open_work_session(
        remote,
        task_id,
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        gitdirs_dir=settings.gitdirs_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    (session.worktree.path / "widget.py").write_text("print('x')\n")  # dirty, uncommitted
    return session


def _subject(remote: str, branch: str) -> str:
    return subprocess.run(
        ["git", "log", "-1", "--format=%s", branch],
        cwd=remote,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


async def test_land_with_a_plan_titles_commit_and_pr_role_colon_title(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-7-api",
            status="approved",
            content=plans.PlanContent(
                role="fix", title="retry the widget", executive_summary="Retries it.", details="d"
            ),
        ),
    )
    _dirty_session(settings, remote, "task-7-api")
    result = await _run_land(settings, remote, "task-7-api")
    assert result.status == "ok" and result.committed is True
    assert _fake_gh["title"] == "fix: retry the widget"
    assert _subject(remote, "task-7-api") == "fix: retry the widget"
    assert "task-7-api" not in _fake_gh["body"]


async def test_land_without_a_plan_falls_back_to_the_branch_name(
    tmp_path: Path, _fake_gh: dict[str, Any]
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    assert state.get_plan(settings.state_db, "task-8-ui") is None
    _dirty_session(settings, remote, "task-8-ui")
    result = await _run_land(settings, remote, "task-8-ui")
    assert result.status == "ok" and result.committed is True
    branch = plans.branch_name("task-8-ui")
    assert _fake_gh["title"] == branch
    assert _subject(remote, branch) == branch
    # The generic summary names no id; the body never lists the task id.
    assert "task-8-ui" not in _fake_gh["body"]


# --- the flow lands the session it is given; the tool gets it from @requires(WORK_SESSION) -------


async def test_run_land_lands_the_given_session_without_opening_one(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)
    head = _rev(session.worktree.path, "HEAD")

    def no_open(*_a: object, **_k: object) -> workspace.WorkSession:
        raise AssertionError("run_land must use the session it is given")

    monkeypatch.setattr(workspace, "open_work_session", no_open)
    result = await run_land(
        LandInputs(target_repo=remote, task_id="task-1"), session, LandDeps(settings=settings)
    )
    assert result.status == "ok"
    assert result.pushed_sha == head
    assert not session.worktree.path.exists()


async def test_land_tool_pushes_the_injected_session_and_removes_it(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    seeded = await _seed_session_with_change(settings, remote)
    head = _rev(seeded.worktree.path, "HEAD")
    opened: list[workspace.WorkSession] = []
    real_open = workspace.open_work_session

    def spy_open(*a: Any, **kw: Any) -> workspace.WorkSession:
        session = real_open(*a, **kw)
        opened.append(session)
        return session

    monkeypatch.setattr(workspace, "open_work_session", spy_open)
    payload = await _land_tool(settings, monkeypatch)(task_id="task-1")
    assert payload["pushed_sha"] == head == _rev(remote, "refs/heads/task-1")
    assert len(opened) == 1  # opened once, by the decorator, and landed from
    assert not opened[0].worktree.path.exists()
    # The lock was released when the tool returned.
    with workspace.session_lock(settings.state_dir / "locks", "task-1"):
        pass


async def test_land_tool_busy_lock_records_an_error_row_and_pushes_nothing(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)
    with workspace.session_lock(settings.state_dir / "locks", "task-1"):
        with pytest.raises(workspace.SessionBusyError, match="a run is already active"):
            await _land_tool(settings, monkeypatch)(task_id="task-1")
    rows = _tool_rows(settings)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["manifest_id"] == "task-1"
    assert not workspace.remote_branch_exists(session.worktree.mirror, "task-1")
    assert session.worktree.path.exists()


async def test_land_tool_without_a_manifest_records_no_row(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match="no manifest for task-1"):
        await _land_tool(settings, monkeypatch)(task_id="task-1")
    assert _tool_rows(settings) == []


async def test_land_cross_fork_uses_the_fork_identity_for_every_gh_and_push_call(
    tmp_path: Path, _fake_gh: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The target_repo (fork) identity is the one that pushes, so it is also the one land hands to
    # fork detection, the parent default-branch probe and the PR create against the parent.
    from centaur.config import IdentityProfile

    fork_identity = workspace.Identity(
        key="github.com/forker",
        host="github.com",
        profile=IdentityProfile(gh_token_command="printf tok"),
    )
    resolved: list[Any] = []

    def fake_resolve(
        target_repo: str, *, override: str = "", identity: Any = None
    ) -> workspace.PrTarget:
        resolved.append(identity)
        return _fork_target()

    probed: list[Any] = []

    def parent_default(remote_url: str, *, identity: Any = None) -> str:
        probed.append((remote_url, identity))
        return "develop"

    pushed: list[Any] = []
    real_push = workspace.push_session_branch

    def spy_push(worktree: workspace.Worktree, **kw: Any) -> None:
        pushed.append(kw.get("identity"))
        real_push(worktree, **{k: v for k, v in kw.items() if k != "identity"})

    monkeypatch.setattr(workspace, "resolve_pr_target", fake_resolve)
    monkeypatch.setattr(workspace, "remote_default_branch", parent_default)
    monkeypatch.setattr(workspace, "push_session_branch", spy_push)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = await _seed_session_with_change(settings, remote)
    session.manifest = session.manifest.model_copy(update={"target_branch": ""})
    session.identity = fork_identity

    result = await run_land(
        LandInputs(target_repo=remote, task_id="task-1"), session, LandDeps(settings=settings)
    )
    assert result.status == "ok"
    assert resolved == [fork_identity]
    assert probed == [(PARENT_REMOTE, fork_identity)]
    assert pushed == [fork_identity]
    assert _fake_gh["target"] == _fork_target()
    assert _fake_gh["identity"] is fork_identity
