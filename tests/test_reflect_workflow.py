from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic_ai.messages import (
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from _model_turn import assert_model_turn, forbid_parent_model, set_model_env, spy_derived_hosts
from centaur import workspace
from centaur.agents.reflect.types import JudgeResult, ReflectReport
from centaur.config import (
    LLMConfig,
    ModelConfig,
    ReflectConfig,
    ServerSettings,
    Settings,
    ToollogConfig,
)
from centaur.sandbox import AgentTurnResult
from centaur.workflows import reflect as reflect_wf
from centaur.workflows.reflect import (
    ADAPTERS,
    FACTORY_ADAPTER,
    ReflectDeps,
    ReflectInputs,
    adapter_for,
    economics,
    lineage,
    load_episode,
    pr_outcome,
    render_transcript,
    run_reflect,
)

TARGET = "git@github.com:acme/foo.git"
REPO_KEY = workspace.repo_name(TARGET)  # acme__foo
PR_URL = "https://github.com/acme/foo/pull/12"
CENTAUR_EMAIL = "centaur@example.com"


try:
    from _toollog_read import recent_tools
    from centaur import toollog
except (
    ImportError
):  # pre-implementation guard: fail per-test, not at collection. Drop once shipped.
    toollog = None  # type: ignore[assignment]


# --- fixtures / helpers ---------------------------------------------------------------------------


def _d(obj: Any) -> Any:
    """A model (or dict) as a plain dict, so assertions don't depend on nested-model vs dict."""
    return obj.model_dump() if hasattr(obj, "model_dump") else obj


def _messages() -> list[Any]:
    msgs = [
        ModelRequest(parts=[UserPromptPart(content="implement the widget")]),
        ModelResponse(
            parts=[ToolCallPart(tool_name="read_file", args={"path": "a.py"}, tool_call_id="c1")]
        ),
        ModelRequest(parts=[ToolReturnPart(tool_name="read_file", content="x", tool_call_id="c1")]),
        ModelResponse(parts=[TextPart(content="done")]),
    ]
    return cast("list[Any]", ModelMessagesTypeAdapter.dump_python(msgs, mode="json"))


_SEQ = iter(range(1_000_000))
_T0 = datetime(2026, 11, 19, tzinfo=UTC)


def _ts() -> str:
    # Monotonic, so insertion order is chronological order.
    return (_T0 + timedelta(seconds=next(_SEQ))).isoformat()


def _tool(
    db: Path,
    tool_uuid: str,
    tool: str,
    *,
    status: str = "ok",
    result: Any = None,
    task_id: str = "task-1",
    repo_key: str | None = REPO_KEY,
    target_repo: str | None = TARGET,
    duration_ms: int | None = 10,
    **attrs: Any,
) -> None:
    """Seed one toollog row (one MCP tool call)."""
    base: dict[str, Any] = {"task_id": task_id}
    if repo_key is not None:
        base["repo_key"] = repo_key
    if target_repo is not None:
        base["target_repo"] = target_repo
    base.update(attrs)
    call = toollog.ToolCall(
        tool_uuid=tool_uuid,
        tool=tool,
        created_at=_ts(),
        timer=toollog.TurnTimer(),
        manifest_id=task_id,
        status=status,
        result=result,
        attributes=base,
    )
    assert toollog.record_tool(db, call)


def _turn(
    db: Path,
    turn_uuid: str,
    tool_uuid: str,
    *,
    status: str = "ok",
    model: str | None = None,
    requests: int | None = None,
    tool_calls: int | None = None,
    total_tokens: int | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    duration_ms: int | None = None,
    messages: list[Any] | None = None,
    **attrs: Any,
) -> None:
    """Seed one turnlog row (one agent turn) under ``tool_uuid``, plus its messagelog rows."""
    rec = toollog.TurnRecord(
        turn_uuid=turn_uuid,
        tool_uuid=tool_uuid,
        status=status,
        created_at=_ts(),
        duration_ms=duration_ms,
        model=model,
        requests=requests,
        tool_calls=tool_calls,
        total_tokens=total_tokens,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
        attributes={"task_id": "task-1", "repo_key": REPO_KEY, **attrs},
    )
    assert toollog.record_turn(db, rec, messages=messages, retention_days=14)


def _episode(db: Path, *, with_land: bool = True) -> None:
    """A full plan -> implement -> verify -> land episode for (task-1, acme__foo).

    Tool calls (toollog): plan draft, plan approve, implement x2 (the second skips warmup),
    verify x2 (one errors), land. Turns (turnlog) hang off them by tool_uuid.
    """
    msgs = _messages()
    # plan draft call: planner + reviewer + internal replan, all ONE call.
    _tool(db, "call-draft", "centaur_plan", mode="draft", centaur_version="0.1.0")
    _turn(
        db,
        "plan-draft",
        "call-draft",
        mode="draft",
        agent="planner",
        model="opus",
        requests=3,
        tool_calls=4,
        total_tokens=100,
        input_tokens=80,
        output_tokens=20,
        duration_ms=1000,
        messages=msgs,
    )
    _turn(
        db,
        "plan-review",
        "call-draft",
        mode="review",
        agent="reviewer",
        model="sonnet",
        requests=2,
        tool_calls=1,
        total_tokens=50,
        input_tokens=40,
        output_tokens=10,
        duration_ms=500,
        review_iteration=2,
        soft_limit_hit=True,
        warnings=["soft request limit hit"],
        messages=msgs,
    )
    _turn(
        db,
        "plan-replan",
        "call-draft",
        mode="revise",
        agent="planner",
        internal_replan=True,
        model="opus",
        requests=1,
        total_tokens=10,
        input_tokens=8,
        output_tokens=2,
        duration_ms=100,
        review_iteration=1,
    )
    # plan approve: parent-only, no turns.
    _tool(
        db,
        "call-approve",
        "centaur_plan",
        mode="approve",
        centaur_version="0.2.0",
        result={"status": "approved"},
    )
    # implement call 1: warmup + implement x2 (review loops).
    _tool(db, "call-impl-1", "centaur_implement", centaur_version="0.2.0")
    _turn(
        db,
        "impl-warmup",
        "call-impl-1",
        stage="warmup",
        model="impl-m",
        requests=4,
        total_tokens=200,
        input_tokens=150,
        output_tokens=50,
        duration_ms=2000,
        messages=msgs,
    )
    _turn(
        db,
        "impl-1",
        "call-impl-1",
        stage="implement",
        model="impl-m",
        review_loop=1,
        requests=5,
        total_tokens=300,
        input_tokens=250,
        output_tokens=50,
        cache_read_tokens=100,
        cache_write_tokens=20,
        reasoning_tokens=5,
        duration_ms=3000,
        messages=msgs,
    )
    _turn(
        db,
        "impl-2",
        "call-impl-1",
        stage="implement",
        model="impl-m",
        review_loop=3,
        requests=1,
        total_tokens=10,
        input_tokens=8,
        output_tokens=2,
        duration_ms=100,
    )
    # implement call 2: warmup skipped -> flagged on the turn that runs; no skipped row.
    _tool(db, "call-impl-2", "centaur_implement", centaur_version="0.2.0")
    _turn(
        db,
        "impl-3",
        "call-impl-2",
        stage="write_tests",
        model="impl-m",
        warmup_skipped=True,
        skip_reason="repo guide already on the manifest",
        requests=1,
        total_tokens=10,
        input_tokens=8,
        output_tokens=2,
        duration_ms=100,
    )
    # verify: one errored call, one ok call.
    _tool(
        db,
        "call-verify-err",
        "centaur_verify",
        status="error",
        centaur_version="0.2.0",
        error="RuntimeError: boom",
    )
    _turn(
        db,
        "verify-err",
        "call-verify-err",
        status="error",
        stage="verify",
        model="impl-m",
        requests=1,
        total_tokens=5,
        input_tokens=4,
        output_tokens=1,
        duration_ms=10,
    )
    _tool(db, "call-verify-ok", "centaur_verify", centaur_version="0.2.0")
    _turn(
        db,
        "verify-ok",
        "call-verify-ok",
        stage="verify",
        model="impl-m",
        requests=2,
        total_tokens=20,
        input_tokens=15,
        output_tokens=5,
        duration_ms=200,
        messages=msgs,
    )
    if with_land:
        # land: PR url + pushed sha in result; base_sha in attributes; no turns.
        _tool(
            db,
            "call-land",
            "centaur_land",
            centaur_version="0.2.0",
            base_sha="base000",
            result={
                "status": "ok",
                "branch": "task-1",
                "pull_request_url": PR_URL,
                "pushed_sha": "c2",
            },
        )


_EPISODE_TOOL_ROWS_WITH_LAND = 7
_EPISODE_TURNS = 9
_WITH_MESSAGES = {"plan-draft", "plan-review", "impl-warmup", "impl-1", "verify-ok"}


def _settings(tmp_path: Path, **reflect: Any) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        reflect=ReflectConfig(**reflect),
        toollog=ToollogConfig(message_retention_days=14),
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


def _commit(oid: str, email: str, date: str = "2026-11-01T00:00:00Z") -> dict[str, Any]:
    return {
        "oid": oid,
        "messageHeadline": f"commit {oid}",
        "authors": [{"email": email, "name": "n", "login": "l"}],
        "committedDate": date,
        "authoredDate": date,
    }


class FakeGh:
    """A GhClient double: canned `gh pr view` JSON, revert search, and diff; records calls."""

    def __init__(
        self,
        *,
        commits: list[dict[str, Any]] | None = None,
        state: str = "MERGED",
        merged_at: str | None = "2026-11-01T01:00:00Z",
        reverts: list[dict[str, Any]] | None = None,
        raise_on_view: bool = False,
    ) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._view = {
            "state": state,
            "mergedAt": merged_at,
            "createdAt": "2026-11-01T00:00:00Z",
            "headRefOid": (commits or [{"oid": "c2"}])[-1]["oid"],
            "title": "feat: add widget",
            "number": 12,
            "commits": commits
            if commits is not None
            else [_commit("c1", CENTAUR_EMAIL), _commit("c2", CENTAUR_EMAIL)],
        }
        self._reverts = reverts or []
        self._raise = raise_on_view

    def pr_view(self, url: str) -> dict[str, Any]:
        self.calls.append(("pr_view", url))
        if self._raise:
            raise workspace.GitError("gh pr view failed: not authenticated")
        return dict(self._view)

    def revert_search(self, repo: str, number: int) -> list[dict[str, Any]]:
        self.calls.append(("revert_search", (repo, number)))
        return list(self._reverts)

    def pr_diff(self, url: str) -> str:
        self.calls.append(("pr_diff", url))
        return "diff --git a/x b/x\n+widget\n"


class FakeJudgeRunner:
    """Records judge turns; returns a JudgeResult-shaped payload (or fails on chosen calls)."""

    def __init__(self, *, fail_on: set[int] | None = None) -> None:
        from centaur.config import ResolvedSandboxPolicy

        self.policy = ResolvedSandboxPolicy()
        self.turns: list[Any] = []
        self.payloads: list[dict[str, Any]] = []
        self._fail_on = fail_on or set()

    def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
        self.turns.append(turn)
        self.payloads.append(payload)
        if len(self.turns) - 1 in self._fail_on:
            return AgentTurnResult(
                exit_code=1, result=None, stdout="", stderr="judge boom", metrics=None
            )
        out = JudgeResult(
            findings=[
                {  # type: ignore[list-item]
                    "lever": "context",
                    "symptom": "re-read a.py",
                    "evidence": "read_file(a.py) twice",
                    # The model's guess; the parent must pin findings to the row it judged.
                    "turn_uuid": "model-guess",
                    "tool": "x",
                    "stage": "y",
                }
            ],
            mismatch=None,
        ).model_dump()
        return AgentTurnResult(
            exit_code=0,
            result=out,
            stdout="",
            stderr="",
            metrics={"requests": 1, "tool_calls": 0, "total_tokens": 42, "messages": []},
            diagnostics={"denials": []},
        )

    def close(self) -> None:  # pragma: no cover
        pass


@pytest.fixture(autouse=True)
def _patch_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    # Model keys are env-only; the parent never builds a model (the child does).
    set_model_env(monkeypatch)
    forbid_parent_model(monkeypatch)


async def _reflect(
    settings: Settings, *, fast: bool, gh: Any, runner: Any = None, target: str = TARGET
) -> ReflectReport:
    deps = ReflectDeps(settings=settings, runner=runner, gh=gh)
    return await run_reflect(ReflectInputs(task_id="task-1", target_repo=target, fast=fast), deps)


# --- loader ---------------------------------------------------------------------------------------


def test_load_episode_scopes_to_one_task_id_and_repo_including_legacy_rows(
    tmp_path: Path,
) -> None:
    db = tmp_path / "toollog.db"
    _tool(db, "mine", "centaur_plan", mode="draft")
    _turn(db, "mine-turn", "mine", agent="planner", messages=_messages())
    # Legacy row: target_repo only, no repo_key -> still part of the episode.
    _tool(db, "legacy", "centaur_implement", repo_key=None)
    _turn(db, "legacy-turn", "legacy", stage="warmup")
    _tool(db, "other-wi", "centaur_plan", task_id="task-2")
    _turn(db, "other-wi-turn", "other-wi")
    _tool(db, "other-repo", "centaur_plan", repo_key="acme__bar", target_repo="git@x:acme/bar")
    _tool(db, "legacy-other", "centaur_verify", repo_key=None, target_repo="git@x:acme/bar.git")
    _tool(db, "refl", "centaur_reflect")
    _turn(db, "refl-judge", "refl", stage="judge", messages=_messages())

    ep = load_episode(db, "task-1", REPO_KEY, retention_days=14)
    assert isinstance(ep, reflect_wf.Episode)
    assert [r["tool_uuid"] for r in ep.tools] == ["mine", "legacy"]  # oldest first, no reflect
    assert {t["turn_uuid"] for t in ep.turns} == {"mine-turn", "legacy-turn"}
    # Turns carry the tool joined in from toollog.
    assert {t["turn_uuid"]: t["tool"] for t in ep.turns} == {
        "mine-turn": "centaur_plan",
        "legacy-turn": "centaur_implement",
    }
    assert ep.with_messages == {"mine-turn"}


def test_load_episode_groups_by_manifest_id_not_attributes(tmp_path: Path) -> None:
    # The episode is selected by the indexed toollog manifest_id column: a row whose attributes
    # carry no task id still groups; reflect's own rows and another repo's rows are dropped.
    db = tmp_path / "toollog.db"

    def seed(tool_uuid: str, tool: str, manifest_id: str, repo_key: str = REPO_KEY) -> None:
        call = toollog.ToolCall(
            tool_uuid=tool_uuid,
            tool=tool,
            created_at=_ts(),
            timer=toollog.TurnTimer(),
            manifest_id=manifest_id,
            status="ok",
            attributes={"repo_key": repo_key},
        )
        assert toollog.record_tool(db, call)

    seed("plan", "centaur_plan", "task-1")
    seed("impl", "centaur_implement", "task-1")
    seed("other-task", "centaur_plan", "task-1-api")
    seed("other-repo", "centaur_plan", "task-1", repo_key="acme__bar")
    seed("refl", "centaur_reflect", "task-1")

    ep = load_episode(db, "task-1", REPO_KEY)
    assert [r["tool_uuid"] for r in ep.tools] == ["plan", "impl"]


def test_load_episode_missing_db_is_empty(tmp_path: Path) -> None:
    ep = load_episode(tmp_path / "nope.db", "task-1", REPO_KEY)
    assert list(ep.tools) == []
    assert list(ep.turns) == []
    assert set(ep.with_messages) == set()


# --- economics ------------------------------------------------------------------------------------


def test_economics_sums_token_columns_per_stage_per_model_and_totals(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    _episode(db)
    ep = load_episode(db, "task-1", REPO_KEY)
    econ = economics(ep.turns)

    impl = [
        _d(s)
        for s in econ.per_stage
        if _d(s)["tool"] == "centaur_implement" and _d(s)["stage"] == "implement"
    ]
    assert len(impl) == 1
    assert impl[0]["turns"] == 2
    assert impl[0]["requests"] == 6
    assert impl[0]["total_tokens"] == 310
    assert impl[0]["input_tokens"] == 258
    assert impl[0]["output_tokens"] == 52
    assert impl[0]["cache_read_tokens"] == 100
    assert impl[0]["cache_write_tokens"] == 20
    assert impl[0]["reasoning_tokens"] == 5
    assert impl[0]["duration_ms"] == 3100

    plan_stages = [_d(s) for s in econ.per_stage if _d(s)["tool"] == "centaur_plan"]
    assert sum(s["requests"] or 0 for s in plan_stages) == 6
    assert sum(s["total_tokens"] or 0 for s in plan_stages) == 160
    assert sum(s["input_tokens"] or 0 for s in plan_stages) == 128

    by_model = {_d(m)["model_id"]: _d(m) for m in econ.per_model}
    assert by_model["impl-m"]["requests"] == 4 + 5 + 1 + 1 + 1 + 2
    assert by_model["impl-m"]["total_tokens"] == 200 + 300 + 10 + 10 + 5 + 20
    assert by_model["impl-m"]["input_tokens"] == 150 + 250 + 8 + 8 + 4 + 15
    assert by_model["opus"]["requests"] == 4
    assert by_model["sonnet"]["input_tokens"] == 40

    totals = _d(econ.totals)
    assert totals["requests"] == 20
    assert totals["total_tokens"] == 705
    assert totals["input_tokens"] == 563
    assert totals["output_tokens"] == 142
    assert totals["cache_read_tokens"] == 100
    assert totals["reasoning_tokens"] == 5
    assert totals["duration_ms"] == 1600 + 5100 + 100 + 210
    assert totals["turns"] == _EPISODE_TURNS
    # Totals agree with the per-stage breakdown.
    assert sum(_d(s)["requests"] or 0 for s in econ.per_stage) == totals["requests"]
    assert sum(_d(s)["input_tokens"] or 0 for s in econ.per_stage) == totals["input_tokens"]


# --- lineage --------------------------------------------------------------------------------------


def test_lineage_counts_calls_from_toollog_loops_skips_soft_limits_warnings_and_errors(
    tmp_path: Path,
) -> None:
    db = tmp_path / "toollog.db"
    _episode(db)
    lin = lineage(load_episode(db, "task-1", REPO_KEY))

    # One per toollog row: the draft (with its reviewer + replan turns) counts once, approve once;
    # an implement call with warmup + review turns counts once.
    assert lin.invocations == {
        "centaur_plan": 2,
        "centaur_implement": 2,
        "centaur_verify": 2,
        "centaur_land": 1,
    }
    assert lin.max_review_loop == 3
    assert lin.max_review_iteration == 2

    # Skipped warmups come from the warmup_skipped flag on the turn that ran.
    skipped = [_d(s) for s in lin.skipped]
    assert len(skipped) == 1
    assert skipped[0]["turn_uuid"] == "impl-3"
    assert skipped[0]["tool"] == "centaur_implement"
    assert skipped[0]["stage"] == "warmup"
    assert skipped[0]["reason"] == "repo guide already on the manifest"

    assert lin.soft_limit_hits == 1
    assert "soft request limit hit" in lin.warnings

    # Errors come from turn rows AND from errored toollog rows.
    errors = [_d(e) for e in lin.error_turns]
    assert any(e["turn_uuid"] == "verify-err" for e in errors)
    assert any(e.get("tool_uuid") == "call-verify-err" and e["turn_uuid"] is None for e in errors)


def test_lineage_internal_replan_and_reviewer_do_not_inflate_call_count(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    _tool(db, "draft", "centaur_plan", mode="draft")
    _turn(db, "d-planner", "draft", mode="draft", agent="planner")
    _turn(db, "d-review", "draft", mode="review", agent="reviewer")
    _turn(db, "d-replan", "draft", mode="revise", agent="planner", internal_replan=True)
    _turn(db, "d-review2", "draft", mode="review", agent="reviewer")
    _tool(db, "revise", "centaur_plan", mode="revise")
    _turn(db, "r-planner", "revise", mode="revise", agent="planner")
    _tool(db, "impl", "centaur_implement")
    for i, stage in enumerate(["warmup", "write_tests", "implement", "review", "implement"]):
        _turn(db, f"i-{i}", "impl", stage=stage)
    lin = lineage(load_episode(db, "task-1", REPO_KEY))
    assert lin.invocations == {"centaur_plan": 2, "centaur_implement": 1}


def test_lineage_collects_denials_from_every_nono_source_key_and_tags_diagnostics(
    tmp_path: Path,
) -> None:
    db = tmp_path / "toollog.db"
    d1 = {"path": "/etc/shadow", "op": "read"}
    d2 = {"service": "com.apple.x", "op": "mach-lookup"}
    d3 = {"host": "evil.example", "op": "connect"}
    _tool(db, "c", "centaur_verify", status="error")
    _turn(
        db,
        "t-sbx",
        "c",
        status="error",
        stage="verify",
        diagnostics={
            "exit_code": 1,
            "denials": [d1],
            "ipc_denials": [d2],
            "violations": [d3],
            "diagnostics": [
                {
                    "code": "command_failed_likely_sandbox",
                    "severity": "warning",
                    "message": "the command may have failed because of the sandbox",
                    "path": "/x",
                }
            ],
        },
    )
    lin = lineage(load_episode(db, "task-1", REPO_KEY))

    denials = _d(lin.sandbox_denials)
    assert denials["count"] == 3
    entries = denials["entries"]
    assert sorted(e["source"] for e in entries) == ["denials", "ipc_denials", "violations"]
    assert {e["turn_uuid"] for e in entries} == {"t-sbx"}

    diags = [_d(x) for x in lin.sandbox_diagnostics]
    assert len(diags) == 1
    assert diags[0]["code"] == "command_failed_likely_sandbox"
    assert diags[0]["severity"] == "warning"
    assert diags[0]["turn_uuid"] == "t-sbx"


@pytest.mark.parametrize(
    "diagnostics",
    [
        None,
        {},
        {"exit_code": 0},
        {"denials": None, "ipc_denials": "nope", "violations": {"a": 1}},
        {"denials": [], "diagnostics": "not-a-list"},
        "garbage",
    ],
)
def test_lineage_tolerates_missing_or_malformed_diagnostics(
    tmp_path: Path, diagnostics: Any
) -> None:
    db = tmp_path / "toollog.db"
    attrs = {} if diagnostics is None else {"diagnostics": diagnostics}
    _tool(db, "c", "centaur_verify")
    _turn(db, "t", "c", stage="verify", **attrs)
    lin = lineage(load_episode(db, "task-1", REPO_KEY))
    assert _d(lin.sandbox_denials)["count"] == 0
    assert _d(lin.sandbox_denials)["entries"] == []
    assert list(lin.sandbox_diagnostics) == []


# --- PR outcome -----------------------------------------------------------------------------------


def _land_row(pushed_sha: str = "c2") -> dict[str, Any]:
    """A centaur_land toollog row: the PR url + pushed sha live in ``result``."""
    return {
        "tool_uuid": "call-land",
        "tool": "centaur_land",
        "status": "ok",
        "result": {"status": "ok", "pull_request_url": PR_URL, "pushed_sha": pushed_sha},
        "attributes": {"task_id": "task-1", "repo_key": REPO_KEY, "base_sha": "base000"},
    }


def test_pr_outcome_merged_time_to_merge_and_followups_after_pushed_sha() -> None:
    gh = FakeGh(
        commits=[
            _commit("c1", CENTAUR_EMAIL),
            _commit("c2", CENTAUR_EMAIL),
            _commit("c3", CENTAUR_EMAIL),
            _commit("c4", "human@example.com"),
        ]
    )
    out = pr_outcome(_land_row("c2"), gh)
    assert out.url == PR_URL
    assert out.merged is True
    assert out.time_to_merge_s == pytest.approx(3600)
    # Tri-state: no revert found is False (or None when unknown) -- never True.
    assert out.reverted in (False, None)
    assert out.followup_commit_count == 2
    assert out.human_followup is True
    assert out.error is None
    # The outcome is computed from `gh pr view`; no review fetch is attempted.
    assert ("pr_view", PR_URL) in gh.calls


def test_pr_outcome_followup_reasons() -> None:
    gh = FakeGh(
        commits=[
            _commit("c1", CENTAUR_EMAIL),
            _commit("c2", CENTAUR_EMAIL),  # pushed_sha
            _commit("c3", CENTAUR_EMAIL),  # after the push
            _commit("c4", "someone@example.com"),  # after the push
        ]
    )
    out = pr_outcome(_land_row("c2"), gh)
    found = {_d(c)["sha"]: (_d(c)["reason"], _d(c)["author_email"]) for c in out.followup_commits}
    # Follow-ups are determined purely by position after pushed_sha, regardless of author.
    assert found == {
        "c3": ("after_pushed_sha", CENTAUR_EMAIL),
        "c4": ("after_pushed_sha", "someone@example.com"),
    }
    assert out.followup_commit_count == 2
    assert out.human_followup is True


def test_pr_outcome_centaur_only_commits_ending_at_pushed_sha_have_no_followup() -> None:
    gh = FakeGh(commits=[_commit("c1", CENTAUR_EMAIL), _commit("c2", CENTAUR_EMAIL)])
    out = pr_outcome(_land_row("c2"), gh)
    assert out.followup_commit_count == 0
    assert list(out.followup_commits) == []
    assert out.human_followup is False


def test_pr_outcome_revert_is_detected() -> None:
    gh = FakeGh(reverts=[{"number": 13, "title": 'Revert "feat: add widget" #12'}])
    out = pr_outcome(_land_row(), gh)
    assert out.reverted is True


def test_pr_outcome_gh_failure_sets_error_and_does_not_raise() -> None:
    out = pr_outcome(_land_row(), FakeGh(raise_on_view=True))
    assert out.error
    assert out.url == PR_URL


def test_pr_outcome_falls_back_to_attributes() -> None:
    row = {
        "tool_uuid": "call-land",
        "tool": "centaur_land",
        "status": "ok",
        "result": None,
        "attributes": {"pull_request_url": PR_URL, "pushed_sha": "c2"},
    }
    gh = FakeGh(commits=[_commit("c1", CENTAUR_EMAIL), _commit("c2", CENTAUR_EMAIL)])
    out = pr_outcome(row, gh)
    assert out.url == PR_URL
    assert out.followup_commit_count == 0


async def test_pr_outcome_uses_the_latest_ok_land_tool_row(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = settings.toollog_db
    _tool(db, "land-old", "centaur_land", result={"pull_request_url": PR_URL, "pushed_sha": "c1"})
    newer = "https://github.com/acme/foo/pull/13"
    _tool(db, "land-new", "centaur_land", result={"pull_request_url": newer, "pushed_sha": "c2"})
    _tool(db, "land-bad", "centaur_land", status="error", result=None)
    gh = FakeGh()
    report = await _reflect(settings, fast=True, gh=gh)
    assert report.outcome is not None
    assert report.outcome.url == newer
    assert ("pr_view", newer) in gh.calls


# --- report-level behaviour (fast pass) -----------------------------------------------------------


def _reflect_tool_rows(settings: Settings) -> list[dict[str, Any]]:
    return [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_reflect"]


async def _reflect_tool(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fast: bool,
    gh: Any,
    runner: Any = None,
) -> dict[str, Any]:
    """Drive the ``centaur_reflect`` MCP tool (so its tool_call scope is exercised)."""
    from centaur.tools import reflect as reflect_tool

    monkeypatch.setattr(reflect_tool, "load_settings", lambda: settings)
    monkeypatch.setattr(reflect_wf, "HostGh", lambda *_a, **_k: gh)
    if runner is not None:
        monkeypatch.setattr(reflect_wf, "AgentTurnRunner", lambda *_a, **_k: runner)
    return await reflect_tool.centaur_reflect(task_id="task-1", target_repo=TARGET, fast=fast)


async def test_fast_report_never_runs_a_sandbox_turn(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    report = await _reflect(settings, fast=True, gh=FakeGh(), runner=runner)

    assert runner.turns == []
    assert report.fast is True
    assert report.task_id == "task-1"
    assert report.repo_key == REPO_KEY
    assert report.episode_rows == _EPISODE_TOOL_ROWS_WITH_LAND
    assert report.episode_turns == _EPISODE_TURNS
    assert report.outcome is not None and report.outcome.merged is True
    assert list(report.findings) == []


async def test_reflect_tool_writes_one_reflect_tool_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _episode(settings.toollog_db)
    payload = await _reflect_tool(settings, monkeypatch, fast=True, gh=FakeGh())

    rows = _reflect_tool_rows(settings)
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["result"] == payload
    assert payload["episode_rows"] == _EPISODE_TOOL_ROWS_WITH_LAND
    # The fast pass runs no judge, so reflect's call has no turnlog children.
    assert toollog.turns_for(settings.toollog_db, [rows[0]["tool_uuid"]]) == []

    # A second reflect excludes its own earlier row from the episode.
    again = await _reflect_tool(settings, monkeypatch, fast=True, gh=FakeGh())
    assert again["episode_rows"] == _EPISODE_TOOL_ROWS_WITH_LAND
    assert len(_reflect_tool_rows(settings)) == 2


async def test_report_lists_distinct_centaur_versions_from_toollog(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _episode(settings.toollog_db)
    report = await _reflect(settings, fast=True, gh=FakeGh())
    assert report.centaur_versions == ["0.1.0", "0.2.0"]


async def test_gh_failure_yields_outcome_error_and_an_otherwise_complete_report(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _episode(settings.toollog_db)
    report = await _reflect(settings, fast=True, gh=FakeGh(raise_on_view=True))
    assert report.outcome is not None
    assert report.outcome.error
    assert _d(report.economics.totals)["requests"] == 20
    assert report.lineage.invocations["centaur_land"] == 1


async def test_missing_land_row_yields_no_outcome_and_a_warning(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _episode(settings.toollog_db, with_land=False)
    gh = FakeGh()
    report = await _reflect(settings, fast=True, gh=gh)
    assert report.outcome is None
    assert any("land" in w.lower() for w in report.warnings)
    assert not [c for c in gh.calls if c[0] == "pr_view"]


async def test_reflect_recording_failure_never_fails_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, max_judged_turns=2)
    _episode(settings.toollog_db)

    def boom(*_a: Any, **_k: Any) -> bool:
        raise RuntimeError("disk full")

    monkeypatch.setattr(toollog, "record_turn", boom)
    monkeypatch.setattr(toollog, "record_tool", boom)
    payload = await _reflect_tool(
        settings, monkeypatch, fast=False, gh=FakeGh(), runner=FakeJudgeRunner()
    )
    assert payload["episode_rows"] == _EPISODE_TOOL_ROWS_WITH_LAND
    assert len(payload["judged_turns"]) == 2


# --- retention: reflect's reads must sweep with the CONFIGURED retention --------------------------


def _settings_with_retention(tmp_path: Path, days: int) -> Settings:
    from centaur.config import ToollogConfig

    server = ServerSettings(
        llm=LLMConfig(),
        toollog=ToollogConfig(message_retention_days=days),
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


def _seed_aged_turn(db: Path, *, age_days: int, retention_days: int) -> None:
    """One task-1 implement call whose single turn (and its messages) is ``age_days`` old."""
    _tool(db, "call-old", "centaur_implement")
    rec = toollog.TurnRecord(
        turn_uuid="old-turn",
        tool_uuid="call-old",
        status="ok",
        created_at=(datetime.now(UTC) - timedelta(days=age_days)).isoformat(),
        attributes={"task_id": "task-1", "repo_key": REPO_KEY},
    )
    assert toollog.record_turn(db, rec, messages=_messages(), retention_days=retention_days)


def _fresh_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a fresh MCP server process: no cached engine, no sweep run yet."""
    monkeypatch.setattr(toollog, "_engines", {})
    monkeypatch.setattr(toollog, "_last_sweep", {})


async def test_reflect_as_first_open_keeps_messages_within_configured_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Configured retention (90d) keeps a 20-day-old transcript a 14d retention would sweep:
    # reflect's episode read is the first open in a fresh process, so it must sweep with 90, not
    # the default, and keep the transcript it is about to judge.
    settings = _settings_with_retention(tmp_path, 90)
    db = settings.toollog_db
    _seed_aged_turn(db, age_days=20, retention_days=90)
    assert toollog.messages_for(db, "old-turn", retention_days=90)

    _fresh_process(monkeypatch)
    report = await _reflect(settings, fast=True, gh=FakeGh())

    assert report.episode_turns == 1
    assert toollog.messages_for(db, "old-turn", retention_days=90), (
        "reflect swept with the default retention instead of the configured one"
    )


async def test_reflect_as_first_open_honours_zero_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With retention 0 configured, the first open (reflect's read) sweeps every message, even a
    # fresh one that a 14-day retention would keep.
    settings = _settings_with_retention(tmp_path, 0)
    db = settings.toollog_db
    _seed_aged_turn(db, age_days=1, retention_days=90)  # written before 0 took effect
    assert toollog.messages_for(db, "old-turn", retention_days=90)

    _fresh_process(monkeypatch)
    await _reflect(settings, fast=True, gh=FakeGh())

    assert toollog.messages_for(db, "old-turn") == [], (
        "reflect swept with the default retention instead of the configured 0"
    )
    # The turn itself is never swept.
    assert [t["turn_uuid"] for t in toollog.turns_for(db, ["call-old"])] == ["old-turn"]


def test_load_episode_forwards_retention_days_to_its_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "toollog.db"
    _seed_aged_turn(db, age_days=20, retention_days=90)

    _fresh_process(monkeypatch)
    episode = load_episode(db, "task-1", REPO_KEY, retention_days=90)

    assert [t["turn_uuid"] for t in episode.turns] == ["old-turn"]
    assert episode.with_messages == {"old-turn"}


# --- full pass (judge) ----------------------------------------------------------------------------


async def test_full_pass_judges_turns_with_messagelog_rows_up_to_the_cap(tmp_path: Path) -> None:
    settings = _settings(tmp_path, max_judged_turns=3)
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    report = await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)

    assert len(runner.turns) == 3
    assert len(report.judged_turns) == 3
    assert set(report.judged_turns) <= _WITH_MESSAGES

    for turn, payload in zip(runner.turns, runner.payloads, strict=True):
        assert turn.module == "centaur.agents.reflect.child"
        assert turn.read_roots == ()
        assert turn.write_roots == ()
        assert turn.target_worktree is None
        assert json.dumps(payload).find("anthropic:claude-sonnet-5-5") != -1
        # The transcript is rendered from messagelog parts.
        assert "implement the widget" in payload["transcript"]
        assert "read_file" in payload["transcript"]

    assert report.findings
    for f in report.findings:
        assert f.lever in {"context", "prompt", "orchestration"}
        assert f.turn_uuid in set(report.judged_turns)
        assert f.evidence


async def test_full_pass_does_not_judge_a_turn_whose_messages_were_swept(tmp_path: Path) -> None:
    from sqlalchemy import delete

    settings = _settings(tmp_path, max_judged_turns=10)
    _episode(settings.toollog_db)
    engine = toollog.open_db(
        settings.toollog_db, message_retention_days=settings.toollog.message_retention_days
    )
    with engine.begin() as conn:
        conn.execute(delete(toollog.messagelog).where(toollog.messagelog.c.turn_uuid == "impl-1"))
    runner = FakeJudgeRunner()
    report = await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)
    assert set(report.judged_turns) == _WITH_MESSAGES - {"impl-1"}
    assert len(runner.turns) == 4


def _transcripts_off(report: ReflectReport) -> list[str]:
    return [w for w in report.warnings if "message_retention_days" in w]


async def test_full_pass_with_zero_retention_warns_transcripts_are_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Retention 0 keeps no transcripts, so the judge has nothing to judge: the report says so
    # (naming the setting to change) instead of silently judging nothing.
    settings = _settings_with_retention(tmp_path, 0)
    _episode(settings.toollog_db)
    _fresh_process(monkeypatch)
    runner = FakeJudgeRunner()
    report = await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)

    assert _transcripts_off(report)
    assert any("[toollog]" in w for w in _transcripts_off(report))
    assert runner.turns == []
    assert report.judged_turns == []
    # The deterministic pass is unaffected.
    assert report.episode_rows == _EPISODE_TOOL_ROWS_WITH_LAND
    assert _d(report.economics.totals)["requests"] == 20
    assert report.lineage.invocations["centaur_land"] == 1
    assert report.outcome is not None and report.outcome.merged is True


async def test_full_pass_with_retention_judges_and_does_not_warn(tmp_path: Path) -> None:
    settings = _settings(tmp_path, max_judged_turns=3)
    assert settings.toollog.message_retention_days > 0
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    report = await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)

    assert runner.turns
    assert report.judged_turns
    assert _transcripts_off(report) == []


async def test_fast_pass_with_zero_retention_does_not_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings_with_retention(tmp_path, 0)
    _episode(settings.toollog_db)
    _fresh_process(monkeypatch)
    report = await _reflect(settings, fast=True, gh=FakeGh())

    assert _transcripts_off(report) == []


async def test_reflect_judge_turns_are_children_of_the_reflect_tool_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, max_judged_turns=3)
    _episode(settings.toollog_db)
    payload = await _reflect_tool(
        settings, monkeypatch, fast=False, gh=FakeGh(), runner=FakeJudgeRunner()
    )

    rows = _reflect_tool_rows(settings)
    assert len(rows) == 1
    reflect_call = rows[0]
    assert reflect_call["result"] == payload
    judge_rows = toollog.turns_for(settings.toollog_db, [reflect_call["tool_uuid"]])
    assert len(judge_rows) == 3
    assert {r["attributes"]["judged_turn_uuid"] for r in judge_rows} == set(payload["judged_turns"])
    for r in judge_rows:
        assert r["tool"] == "centaur_reflect"
        assert r["tool_uuid"] == reflect_call["tool_uuid"]
        assert r["attributes"]["stage"] == "judge"
        assert r["attributes"]["task_id"] == "task-1"
        assert r["attributes"]["repo_key"] == REPO_KEY
        assert r["attributes"]["adapter"] == FACTORY_ADAPTER.name
        assert r["model"] == "anthropic:claude-sonnet-5-5"
        assert r["total_tokens"] == 42
        assert "messages" not in r["attributes"]
    # No separate "reflect" turn row: the reflect call itself is the toollog row.
    assert not [r for r in judge_rows if r["attributes"].get("stage") == "reflect"]


async def test_unknown_tool_is_skipped_no_adapter_and_failed_judge_is_judge_error(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, max_judged_turns=10)
    db = settings.toollog_db
    _tool(db, "c-mystery", "centaur_mystery")
    _turn(db, "mystery", "c-mystery", stage="x", messages=_messages())
    _tool(db, "c-impl", "centaur_implement")
    _turn(db, "impl-a", "c-impl", stage="implement", messages=_messages())
    _turn(db, "impl-b", "c-impl", stage="implement", messages=_messages())
    runner = FakeJudgeRunner(fail_on={0})
    report = await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)

    skipped = {_d(s)["turn_uuid"]: _d(s)["reason"] for s in report.skipped_judgments}
    assert skipped.get("mystery") == "no_adapter"
    assert "judge_error" in skipped.values()
    assert len(runner.turns) == 2
    assert len(report.judged_turns) == 1
    assert report.economics is not None


def test_adapter_dispatch_maps_factory_tools() -> None:
    for tool in ("centaur_plan", "centaur_implement", "centaur_verify", "centaur_land"):
        assert adapter_for(tool) is FACTORY_ADAPTER
        assert tool in FACTORY_ADAPTER.tools
    assert adapter_for("centaur_mystery") is None
    assert adapter_for("centaur_reflect") is None


async def test_registering_an_adapter_makes_a_new_tool_judgeable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = dataclasses.replace(
        FACTORY_ADAPTER, name="custom", tools=frozenset({"centaur_mystery"})
    )
    monkeypatch.setitem(ADAPTERS, "centaur_mystery", custom)
    assert adapter_for("centaur_mystery") is custom

    settings = _settings(tmp_path)
    _tool(settings.toollog_db, "c-mystery", "centaur_mystery")
    _turn(settings.toollog_db, "mystery", "c-mystery", stage="x", messages=_messages())
    runner = FakeJudgeRunner()
    report = await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)
    assert report.judged_turns == ["mystery"]
    assert not [s for s in report.skipped_judgments if _d(s)["reason"] == "no_adapter"]


# --- transcript -----------------------------------------------------------------------------------


def test_render_transcript_is_compact_and_names_tool_calls() -> None:
    out = render_transcript(_messages(), max_tokens=10_000)
    assert "implement the widget" in out
    assert "read_file" in out
    assert "done" in out
    assert "truncated" not in out.lower()
    # Compact: much smaller than the raw pydantic-ai JSON (no usage/timestamps noise).
    assert len(out) < len(json.dumps(_messages()))


def test_render_transcript_truncates_past_the_token_cap() -> None:
    big = [
        ModelRequest(parts=[UserPromptPart(content="prompt")]),
        *[
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name=f"tool_{i}", args={"q": "y" * 400}, tool_call_id=f"{i}")
                ]
            )
            for i in range(200)
        ],
    ]
    msgs = ModelMessagesTypeAdapter.dump_python(big, mode="json")
    out = render_transcript(cast("list[Any]", msgs), max_tokens=500)
    assert "truncated" in out.lower()
    # ~4 chars per token, with slack for the marker line.
    assert len(out) <= 500 * 4 + 200
    assert "tool_0" in out


def test_render_transcript_tolerates_empty_or_garbage() -> None:
    assert isinstance(render_transcript([], max_tokens=100), str)
    assert isinstance(
        render_transcript(cast("list[Any]", [{"kind": "weird"}]), max_tokens=100), str
    )


# --- reasoning effort in the judge payload -------------------------------------------------------


async def test_judge_payload_carries_the_judge_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, max_judged_turns=3, defaults=ModelConfig(reasoning="low"))
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)
    assert runner.payloads
    for payload in runner.payloads:
        assert payload["model"]["thinking"] == "low"


async def test_judge_payload_inherits_the_llm_default_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ServerSettings(
        llm=LLMConfig(default_reasoning="medium"),
        reflect=ReflectConfig(max_judged_turns=3),
        state_dir=str(tmp_path / "state"),
    )
    settings = Settings(path=tmp_path / "config.toml", server=server)
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)
    assert runner.payloads
    for payload in runner.payloads:
        assert payload["model"]["thinking"] == "medium"


async def test_judge_payload_effort_is_none_by_default(tmp_path: Path) -> None:
    settings = _settings(tmp_path, max_judged_turns=3)
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)
    assert runner.payloads
    for payload in runner.payloads:
        assert "thinking" in payload["model"]
        assert payload["model"]["thinking"] is None


async def test_judge_effort_is_sent_unfiltered_as_thinking(tmp_path: Path) -> None:
    # No runtime supported_effort() drop: the configured effort is the generic thinking setting.
    settings = _settings(tmp_path, max_judged_turns=3, defaults=ModelConfig(reasoning="xhigh"))
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    report = await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)
    assert len(report.judged_turns) == 3
    for payload in runner.payloads:
        assert payload["model"]["thinking"] == "xhigh"


async def test_judge_turns_carry_only_the_model_descriptor(tmp_path: Path) -> None:
    settings = _settings(tmp_path, max_judged_turns=3)
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)
    assert runner.payloads
    for payload, turn in zip(runner.payloads, runner.turns, strict=True):
        assert_model_turn(payload, turn, settings, "reflect.judge")
        assert turn.model_api_key == "sk-ant-test"
        assert turn.model_base_url is None


async def test_judge_derived_hosts_are_the_model_hosts_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The derived hosts are the model provider hosts only.
    seen = spy_derived_hosts(monkeypatch)
    settings = _settings(tmp_path, max_judged_turns=3)
    _episode(settings.toollog_db)
    await _reflect(settings, fast=False, gh=FakeGh(), runner=FakeJudgeRunner())
    assert {kind for kind, _ in seen} == {"describe", "sandbox_attributes"}
    for _kind, hosts in seen:
        assert hosts == settings.model_hosts


async def test_owned_judge_runner_allows_only_the_model_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, max_judged_turns=1)
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    hosts_seen: list[tuple[str, ...]] = []

    def _make(*hosts: str, **_k: Any) -> FakeJudgeRunner:
        hosts_seen.append(hosts)
        return runner

    monkeypatch.setattr(reflect_wf, "AgentTurnRunner", _make)
    await _reflect(settings, fast=False, gh=FakeGh(), runner=None)
    assert hosts_seen == [settings.model_hosts]


# --- turn telemetry goes through toollog.record_turn_safe -----------------------------------------


async def test_reflect_judge_turns_are_written_by_record_turn_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _turn_spy import spy_record_turn_safe
    from centaur import toollog

    settings = _settings(tmp_path, max_judged_turns=3)
    _episode(settings.toollog_db)
    calls = spy_record_turn_safe(monkeypatch)
    payload = await _reflect_tool(
        settings, monkeypatch, fast=False, gh=FakeGh(), runner=FakeJudgeRunner()
    )
    assert len(calls) == 3
    assert {c["attributes"]["judged_turn_uuid"] for c in calls} == set(payload["judged_turns"])
    for call in calls:
        assert call["attributes"]["stage"] == "judge"
        assert call["attributes"]["task_id"] == "task-1"
        assert call["model"] == "anthropic:claude-sonnet-5-5"
        assert call["retention_days"] == settings.toollog.message_retention_days
    rows = _reflect_tool_rows(settings)
    assert len(toollog.turns_for(settings.toollog_db, [rows[0]["tool_uuid"]])) == 3


def _assert_retry_budget(payload: dict[str, Any], rc: Any) -> None:
    """The turn payload's ``model`` dict carries the resolved transient-retry policy + timeout."""
    model = payload["model"]
    assert model["model_attempts"] == rc.model_attempts
    assert model["model_backoff_seconds"] == rc.model_backoff_seconds
    assert model["timeout_seconds"] == rc.timeout_seconds


async def test_judge_payload_carries_the_model_retry_policy(tmp_path: Path) -> None:
    settings = _settings(tmp_path, max_judged_turns=3)
    _episode(settings.toollog_db)
    runner = FakeJudgeRunner()
    await _reflect(settings, fast=False, gh=FakeGh(), runner=runner)
    assert runner.payloads
    rc = settings.resolved_model_config("reflect.judge")
    for payload in runner.payloads:
        _assert_retry_budget(payload, rc)


def test_lineage_counts_soft_limit_hits_from_child_metrics(tmp_path: Path) -> None:
    # A turn row built from the child's metrics.json (soft_limit_hit set by _write_metrics when
    # the run reached its soft limit) is counted; a below-soft-limit row (no key) is not.
    db = tmp_path / "toollog.db"
    _episode(db)
    base = lineage(load_episode(db, "task-1", REPO_KEY)).soft_limit_hits
    for uuid, metrics in (
        ("hit", {"requests": 48, "soft_limit_hit": True}),
        ("below", {"requests": 12}),
    ):
        rec = toollog.new_turn_record(status="ok", metrics=metrics)
        rec = dataclasses.replace(
            rec,
            turn_uuid=uuid,
            tool_uuid="call-draft",
            created_at=_ts(),
            attributes={"task_id": "task-1", "repo_key": REPO_KEY, **rec.attributes},
        )
        assert toollog.record_turn(db, rec)
    assert lineage(load_episode(db, "task-1", REPO_KEY)).soft_limit_hits == base + 1


# --- identity profiles: HostGh runs gh as the PR URL profile ------------------------------------


def test_host_gh_pr_view_and_diff_use_the_pr_url_profile_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from centaur.config import IdentityProfile

    monkeypatch.setenv("GH_TOKEN", "inherited-token")
    seen: list[tuple[list[str], dict[str, str] | None]] = []
    real_run = workspace.subprocess.run

    def fake_run(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, str) or cmd[0] != "gh":
            return real_run(cmd, *a, **kw)  # the profile's token command
        env = kw.get("env")
        seen.append((list(cmd), None if env is None else dict(env)))
        stdout = json.dumps({"number": 2}) if cmd[1:3] == ["pr", "view"] else "diff --git a b\n"
        return workspace.subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(workspace.subprocess, "run", fake_run)
    gh = reflect_wf.HostGh(
        {
            "github.com/salesforce-misc": IdentityProfile(gh_token_command="printf 'tok-misc\\n'"),
            "github.com/other": IdentityProfile(gh_token_command="printf 'tok-other\\n'"),
        }
    )
    url = "https://github.com/Salesforce-Misc/centaur/pull/2"
    assert gh.pr_view(url) == {"number": 2}
    assert gh.pr_diff(url).startswith("diff --git")
    assert [c[1:3] for c, _ in seen] == [["pr", "view"], ["pr", "diff"]]
    for cmd, env in seen:
        assert env is not None and env["GH_TOKEN"] == "tok-misc", cmd


def test_host_gh_revert_search_uses_the_viewed_pr_url_profile_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from centaur.config import IdentityProfile

    monkeypatch.setenv("GH_TOKEN", "inherited-token")
    seen: list[tuple[list[str], dict[str, str] | None]] = []
    real_run = workspace.subprocess.run

    def fake_run(cmd: Any, *a: Any, **kw: Any) -> Any:
        if isinstance(cmd, str) or cmd[0] != "gh":
            return real_run(cmd, *a, **kw)  # the profile's token command
        env = kw.get("env")
        seen.append((list(cmd), None if env is None else dict(env)))
        stdout = json.dumps({"number": 2}) if cmd[1:3] == ["pr", "view"] else "[]"
        return workspace.subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(workspace.subprocess, "run", fake_run)
    gh = reflect_wf.HostGh(
        {"github.com/salesforce-misc": IdentityProfile(gh_token_command="printf 'tok-misc\\n'")}
    )
    gh.pr_view("https://github.com/Salesforce-Misc/centaur/pull/2")
    assert gh.revert_search("Salesforce-Misc/centaur", 2) == []
    cmd, env = seen[-1]
    assert cmd[1:3] == ["pr", "list"]
    assert cmd[cmd.index("--repo") + 1] == "github.com/Salesforce-Misc/centaur"
    assert env is not None and env["GH_TOKEN"] == "tok-misc"


@pytest.mark.parametrize("host", ["first.invalid", "other.invalid"])
def test_host_gh_uses_enterprise_token_only_on_the_configured_host(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setenv("GH_HOST", "first.invalid")
    monkeypatch.setenv("GH_ENTERPRISE_TOKEN", "token")
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        commands.append(cmd)
        expected = "token" if host == "first.invalid" else None
        assert kwargs["env"].get("GH_ENTERPRISE_TOKEN") == expected
        return workspace.subprocess.CompletedProcess(cmd, 0, stdout="{}")

    monkeypatch.setattr(workspace.subprocess, "run", fake_run)
    gh = reflect_wf.HostGh()
    url = f"https://{host}/acme/repo/pull/7"
    gh.pr_view(url)
    gh.pr_diff(url)
    gh.revert_search("acme/repo", 7)
    assert [cmd[3] for cmd in commands[:2]] == [url, url]
    assert commands[2][3:5] == ["--repo", f"{host}/acme/repo"]
