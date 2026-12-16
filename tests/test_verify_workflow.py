from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from _model_turn import assert_model_turn, forbid_parent_model, set_model_env, spy_derived_hosts
from centaur import plans, state, workspace
from centaur.agents.implement.types import CheckTarget, RepoGuide
from centaur.config import (
    BuildenvConfig,
    ImplementConfig,
    LLMConfig,
    ResolvedSandboxPolicy,
    ServerSettings,
    Settings,
    ToollogConfig,
)
from centaur.sandbox import AgentTurnResult, AgentTurnRunner
from centaur.workflows.verify import VerifyDeps, VerifyInputs, run_verify

try:
    from _toollog_read import recent_tools
    from centaur import toollog
except (
    ImportError
):  # pre-implementation guard: fail per-test, not at collection. Drop once shipped.
    toollog = None  # type: ignore[assignment]

# A request + response in pydantic-ai's serialized message shape (all_messages_json, 2.68.0).
_MESSAGES: list[dict[str, Any]] = [
    {"parts": [{"content": "verify", "part_kind": "user-prompt"}], "kind": "request"},
    {
        "parts": [{"content": "pass", "part_kind": "text"}],
        "usage": {"input_tokens": 300, "output_tokens": 20},
        "model_name": "claude-opus",
        "kind": "response",
    },
]


def _turn_rows(settings: Settings) -> list[dict[str, Any]]:
    """Every turnlog row, newest first."""
    from sqlalchemy import select

    if not settings.toollog_db.exists():
        return []
    engine = toollog.open_db(settings.toollog_db)
    stmt = select(toollog.turnlog).order_by(toollog.turnlog.c.id.desc())
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings()]


class FakeRunner:
    """Scripted runner: returns a VerifyResult-shaped payload and records the turn payload."""

    def __init__(
        self,
        *,
        verdict: str = "pass",
        criteria_echo: list[dict[str, str]] | None = None,
        verdicts: list[dict[str, Any]] | None = None,
    ) -> None:
        self.policy = ResolvedSandboxPolicy()
        self.payloads: list[dict[str, Any]] = []
        self._verdict = verdict
        self._criteria = criteria_echo
        self._verdicts = verdicts

    def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
        self.payloads.append(payload)
        criteria = self._criteria if self._criteria is not None else payload.get("criteria", [])
        out: dict[str, Any] = {
            "verdict": self._verdict,
            "summary": "Ran the checks.",
            "criteria": criteria,
            "criteria_met": self._verdicts
            if self._verdicts is not None
            else [{"criterion": c, "met": True, "evidence": "x"} for c in criteria],
            "checks": [{"command": "uv run pytest -q", "passed": True, "output_excerpt": "ok"}],
            "findings": []
            if self._verdict == "pass"
            else [{"observation": "b", "suggestion": "f", "location": "x.py"}],
            "_trace_id": "beef" * 8,
        }
        return AgentTurnResult(
            exit_code=0,
            result=out,
            stdout="",
            stderr="",
            metrics={
                "requests": 3,
                "tool_calls": 2,
                "total_tokens": 500,
                "input_tokens": 450,
                "output_tokens": 50,
                "messages": _MESSAGES,
            },
            diagnostics={"denials": []},
        )

    def close(self) -> None:  # pragma: no cover
        pass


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


def _settings(tmp_path: Path, *, buildenv: BuildenvConfig | None = None) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        implement=ImplementConfig(),
        toollog=ToollogConfig(message_retention_days=14),
        state_dir=str(tmp_path / "state"),
        buildenv=buildenv or BuildenvConfig(),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


@pytest.fixture(autouse=True)
def _model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Model keys are env-only; the parent never builds a model (the child does).
    set_model_env(monkeypatch)
    forbid_parent_model(monkeypatch)


def _open_session(settings: Settings, inputs: VerifyInputs) -> workspace.WorkSession:
    """Open (reuse or create) the task's work session, as ``@requires(WORK_SESSION)`` would."""
    return workspace.open_work_session(
        inputs.target_repo,
        inputs.task_id,
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )


async def _run(settings: Settings, inputs: VerifyInputs, runner: FakeRunner) -> Any:
    # No credential provider: a verify turn needs only the model key. The session comes in from
    # the tool's @requires(WORK_SESSION); the flow never opens one itself.
    deps = VerifyDeps(settings=settings, runner=cast("AgentTurnRunner | None", runner))
    return await run_verify(inputs, _open_session(settings, inputs), deps)


async def test_verify_runs_on_the_given_session_without_opening_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    inputs = VerifyInputs(target_repo=remote, task_id="task-5")
    session = _open_session(settings, inputs)

    def no_open(*_a: object, **_k: object) -> workspace.WorkSession:
        raise AssertionError("run_verify must use the session it is given")

    monkeypatch.setattr(workspace, "open_work_session", no_open)
    runner = FakeRunner(verdict="pass")
    deps = VerifyDeps(settings=settings, runner=cast("AgentTurnRunner | None", runner))
    result = await run_verify(inputs, session, deps)
    assert result.status == "ok"
    assert runner.payloads[0]["base_sha"] == session.manifest.base_sha


async def test_verify_runs_and_persists_the_verdict(tmp_path: Path) -> None:
    from centaur.requirements import AcceptanceCriterion

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    # Seed a session so verify attaches (and give it discovered commands on the manifest).
    session = workspace.open_work_session(
        remote,
        "task-5",
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    # The repo guide is the task-independent cache in state.db's repo_guide table.
    state.put_repo_guide(
        settings.state_db,
        session.manifest.repo_key,
        RepoGuide(
            summary="python via uv",
            targets=[
                CheckTarget(name="unit", kind="test", command="uv run pytest -q", setup=["uv sync"])
            ],
        ),
    )

    _seed_requirements(settings, "task-5", ["builds cleanly"])
    runner = FakeRunner(verdict="pass")
    inputs = VerifyInputs(target_repo=remote, task_id="task-5", context="builds cleanly")
    result = await _run(settings, inputs, runner)

    assert result.status == "ok"
    assert result.verdict == "pass"
    assert result.criteria == [AcceptanceCriterion(name="AC-1", description="builds cleanly")]
    assert result.checks_total == 1 and result.checks_passed == 1
    assert result.trace_id == "beef" * 8

    # The verdict is a projection, not persisted on the manifest: the flow returns the full typed
    # result so the tool can record it (land reads it back from the event log).
    assert result.result is not None
    assert result.result.passed

    # The child received the discovered repo guide + the rubric.
    payload = runner.payloads[0]
    assert payload["repo_guide"]["targets"][0]["command"] == "uv run pytest -q"
    assert payload["repo_guide"]["targets"][0]["setup"] == ["uv sync"]
    assert payload["criteria"] == [{"name": "AC-1", "description": "builds cleanly"}]
    # The child works out the change with git against the pinned base; no parent-computed diff.
    assert payload["base_sha"] == session.manifest.base_sha
    assert "diff" not in payload
    # No probe-derived limits cross: the child resolves window + output budget from pydantic-ai.
    assert "compaction_trigger_tokens" not in payload["model"]
    assert "context_window" not in payload["model"]


def _seed_requirements(settings: Settings, task_id: str, criteria: list[str]) -> None:
    from centaur.requirements import Requirements, assign_names

    state.put_requirements(
        settings.state_db,
        Requirements(
            task_id=task_id,
            description="the story",
            acceptance_criteria=assign_names(criteria),
        ),
    )


async def test_verify_rubric_is_the_requirements_ac_not_plan_or_context(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    # A plan row and a context with OTHER text must never become the rubric.
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-6",
            status="approved",
            content=plans.PlanContent(
                title="t",
                executive_summary="s",
                details="d",
                test_plan=["plan-only criterion"],
            ),
        ),
    )
    _seed_requirements(settings, "task-6", ["criterion A", "criterion B"])

    runner = FakeRunner(verdict="pass")
    inputs = VerifyInputs(
        target_repo=remote, task_id="task-6", context="look at the retry path\ncontext-only line"
    )
    result = await _run(settings, inputs, runner)
    expected = [
        {"name": "AC-1", "description": "criterion A"},
        {"name": "AC-2", "description": "criterion B"},
    ]
    assert runner.payloads[0]["criteria"] == expected
    assert [c.model_dump() for c in result.criteria] == expected
    # context is passed only as focus hints.
    assert runner.payloads[0]["context"] == "look at the retry path\ncontext-only line"
    sent = str(runner.payloads[0]["criteria"])
    assert "context-only line" not in sent
    assert "plan-only criterion" not in sent


async def test_verify_does_not_fall_back_to_the_plan_without_requirements(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-7",
            status="approved",
            content=plans.PlanContent(
                title="t", executive_summary="s", details="d", test_plan=["x"]
            ),
        ),
    )
    runner = FakeRunner(verdict="pass", criteria_echo=[])
    result = await _run(settings, VerifyInputs(target_repo=remote, task_id="task-7"), runner)
    assert runner.payloads[0]["criteria"] == []
    assert result.criteria == []
    # Unguided: no requirements text is pinned either.
    assert not runner.payloads[0].get("requirements")


async def test_verify_payload_carries_the_rendered_requirements(tmp_path: Path) -> None:
    # The authoritative description + AC are pinned in the verifier's system prompt, so the parent
    # threads the render_requirements_prompt snapshot alongside the criteria list.
    from centaur.requirements import render_requirements_prompt

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    _seed_requirements(settings, "task-6", ["criterion A", "criterion B"])
    runner = FakeRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-6"), runner)
    payload = runner.payloads[0]
    row = state.get_requirements(settings.state_db, "task-6")
    assert row is not None
    assert payload["requirements"] == render_requirements_prompt(row)
    text = str(payload["requirements"])
    assert "the story" in text
    assert "AC-1" in text and "criterion A" in text
    assert "AC-2" in text and "criterion B" in text


async def test_verify_result_carries_typed_ac_consistently(tmp_path: Path) -> None:
    from centaur.agents.verify.types import CriterionVerdict, VerifyResult
    from centaur.requirements import AcceptanceCriterion

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    _seed_requirements(settings, "task-5", ["widget renders", "widget retries"])
    runner = FakeRunner(verdict="pass")
    out = await _run(settings, VerifyInputs(target_repo=remote, task_id="task-5"), runner)

    expected = [
        AcceptanceCriterion(name="AC-1", description="widget renders"),
        AcceptanceCriterion(name="AC-2", description="widget retries"),
    ]
    assert out.criteria == expected
    assert out.result is not None
    assert isinstance(out.result, VerifyResult)
    assert out.result.criteria == expected
    assert all(isinstance(v, CriterionVerdict) for v in out.result.criteria_met)
    assert [v.criterion for v in out.result.criteria_met] == expected
    # The recorded (dumped) shape carries the AC-N names.
    dumped = out.result.model_dump(mode="json")
    assert dumped["criteria"][0] == {"name": "AC-1", "description": "widget renders"}
    assert dumped["criteria_met"][1]["criterion"] == {
        "name": "AC-2",
        "description": "widget retries",
    }


async def test_verify_drops_unknown_ac_verdict_and_reports_missing_as_unmet(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    _seed_requirements(settings, "task-5", ["widget renders", "widget retries"])
    rubric = [
        {"name": "AC-1", "description": "widget renders"},
        {"name": "AC-2", "description": "widget retries"},
    ]
    runner = FakeRunner(
        verdict="pass",
        criteria_echo=rubric,
        verdicts=[
            {"criterion": rubric[0], "met": True, "evidence": "rendered"},
            {
                "criterion": {"name": "AC-99", "description": "invented"},
                "met": True,
                "evidence": "made up",
            },
        ],
    )
    with caplog.at_level(logging.WARNING):
        out = await _run(settings, VerifyInputs(target_repo=remote, task_id="task-5"), runner)

    assert out.result is not None
    by_name = {v.criterion.name: v for v in out.result.criteria_met}
    assert set(by_name) == {"AC-1", "AC-2"}  # AC-99 dropped
    assert by_name["AC-1"].met is True
    assert by_name["AC-2"].met is False  # no verdict -> reported unmet
    assert by_name["AC-2"].evidence == ""
    assert by_name["AC-2"].criterion.description == "widget retries"
    assert any("AC-99" in r.getMessage() for r in caplog.records)
    # The model said "pass" but left AC-2 unmet: the overall verdict must be downgraded to fail, so
    # land never renders PASS over an unmet authoritative criterion.
    assert out.result.verdict == "fail"
    assert out.result.passed is False
    assert out.verdict == "fail"


async def test_verify_raises_on_turn_error(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)

    class ErroringRunner(FakeRunner):
        def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
            self.payloads.append(payload)
            return AgentTurnResult(
                exit_code=1, result=None, stdout="", stderr="boom", metrics=None, diagnostics=None
            )

    inputs = VerifyInputs(target_repo=remote, task_id="task-9")
    with pytest.raises(Exception, match="verify turn failed"):
        await _run(settings, inputs, ErroringRunner())


async def test_verify_row_carries_repo_key_and_model_id(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    inputs = VerifyInputs(target_repo=remote, task_id="task-8", context="")
    await _run(settings, inputs, FakeRunner(verdict="pass"))

    rows = _turn_rows(settings)
    assert len(rows) == 1
    attrs = rows[0]["attributes"]
    assert attrs["task_id"] == "task-8"
    assert attrs["repo_key"] == workspace.repo_name(remote)
    assert attrs["model_id"] == settings.agent_model("verify.verifier")


async def test_verify_row_carries_cache_and_token_metrics(tmp_path: Path) -> None:
    class CacheMetricsRunner(FakeRunner):
        def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
            res = super().run(turn, payload, scratch=scratch)
            res.metrics = {
                **(res.metrics or {}),
                "input_tokens": 400,
                "output_tokens": 50,
                "cache_hit_ratio": 0.5,
                "cache_read_tokens": 200,
                "cache_write_tokens": 90,
            }
            return res

    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    inputs = VerifyInputs(target_repo=remote, task_id="task-8", context="")
    await _run(settings, inputs, CacheMetricsRunner(verdict="pass"))

    rows = _turn_rows(settings)
    assert len(rows) == 1
    row = rows[0]
    # Token counts are concrete columns; only the derived ratio stays in attributes.
    assert row["input_tokens"] == 400
    assert row["output_tokens"] == 50
    assert row["cache_read_tokens"] == 200
    assert row["cache_write_tokens"] == 90
    attrs = row["attributes"]
    assert attrs["cache_hit_ratio"] == 0.5
    for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
        assert key not in attrs


class RecordingRunner(FakeRunner):
    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.turns: list[Any] = []
        self.scratches: list[Path] = []

    def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
        self.turns.append(turn)
        self.scratches.append(scratch)
        return super().run(turn, payload, scratch=scratch)


_POM_RELEASE_21 = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <groupId>com.example</groupId>
  <artifactId>svc</artifactId>
  <version>1.0</version>
  <properties>
    <maven.compiler.release>21</maven.compiler.release>
  </properties>
</project>
"""


def _init_maven_origin(path: Path) -> str:
    """An origin whose root pom pins maven.compiler.release=21 (the sole JDK source)."""
    path.mkdir(parents=True)

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)

    run("init", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (path / "README.md").write_text("hi\n")
    (path / "pom.xml").write_text(_POM_RELEASE_21)
    run("add", "-A")
    run("commit", "-m", "init")
    bare = path.parent / "origin.git"
    subprocess.run(
        ["git", "clone", "--bare", str(path), str(bare)], check=True, capture_output=True
    )
    return str(bare)


async def test_verify_turn_carries_deps_root_and_java_home_from_the_pom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.sandbox import buildenv

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    jdk = tmp_path / "jdk-21"
    jdk.mkdir()
    asked: list[int | None] = []

    def _fake_java_home(release: int | None) -> Path | None:
        asked.append(release)
        return jdk if release == 21 else None

    monkeypatch.setattr(buildenv, "_java_home", _fake_java_home)
    monkeypatch.setattr(buildenv, "ensure_jdk_truststore", lambda *_a, **_k: None)

    remote = _init_maven_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    session = workspace.open_work_session(
        remote,
        "task-5",
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        locks_dir=settings.state_dir / "locks",
        state_db=settings.state_db,
    )
    # The cached guide carries no Java release: the JDK comes from the worktree's root pom.
    state.put_repo_guide(settings.state_db, session.manifest.repo_key, RepoGuide(summary="maven"))

    runner = RecordingRunner(verdict="pass")
    inputs = VerifyInputs(target_repo=remote, task_id="task-5", context="")
    await _run(settings, inputs, runner)

    turn = runner.turns[0]
    assert turn.deps_root == settings.deps_dir
    assert turn.java_home == jdk
    assert 21 in asked
    assert settings.deps_dir.is_dir()
    assert not runner.scratches[0].exists()
    protocol = runner.payloads[0]["sandbox_protocol"]
    assert str(settings.deps_dir) in protocol
    assert "JAVA_HOME" in protocol

    rows = _turn_rows(settings)
    sandbox = rows[0]["sandbox"]
    assert "sandbox" not in rows[0]["attributes"]
    assert sandbox["deps_root"] == str(settings.deps_dir)
    assert sandbox["java_home"] == str(jdk)


async def test_verify_turn_is_a_child_of_the_tool_call(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    inputs = VerifyInputs(target_repo=remote, task_id="task-8", context="")
    async with toollog.tool_call(settings.toollog_db, "centaur_verify") as call:
        await _run(settings, inputs, FakeRunner(verdict="pass"))
    rows = _turn_rows(settings)
    assert len(rows) == 1
    row = rows[0]
    assert row["tool_uuid"] == call.tool_uuid
    assert row["model"] == settings.agent_model("verify.verifier")
    assert row["requests"] == 3
    assert row["tool_calls"] == 2
    assert row["total_tokens"] == 500
    assert row["input_tokens"] == 450
    assert row["output_tokens"] == 50
    assert "messages" not in row["attributes"]
    assert [
        m["message_index"]
        for m in toollog.messages_for(settings.toollog_db, row["turn_uuid"], retention_days=14)
    ] == [0, 1]
    tools = [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_verify"]
    assert [t["tool_uuid"] for t in tools] == [call.tool_uuid]


# --- [verify] model + reasoning effort -----------------------------------------------------------


def _verify_settings(
    tmp_path: Path,
    *,
    llm: dict[str, Any] | None = None,
    verify_model: str | None = None,
    verify_reasoning: Any = None,
) -> Settings:
    from centaur import config

    server = ServerSettings(
        llm=LLMConfig(**(llm or {})),
        # [implement] carries its own config; verify must NOT inherit it (verify has own budgets).
        implement=ImplementConfig(
            defaults=config.ModelConfig(model="anthropic:claude-opus-5-5", reasoning="high")
        ),
        # The verifier override carries model + effort; defaults supply the budgets.
        verify=config.VerifyConfig(
            verifier=config.ModelConfig(model=verify_model, reasoning=verify_reasoning)
        ),
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


async def test_verify_uses_verify_model_not_impl_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _verify_settings(tmp_path, verify_model="anthropic:claude-sonnet-5-5")
    assert settings.agent_model("verify.verifier") != settings.agent_model("implement.implementer")
    runner = FakeRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)

    assert runner.payloads[0]["model"]["model_id"] == "anthropic:claude-sonnet-5-5"
    rows = _turn_rows(settings)
    assert len(rows) == 1
    assert rows[0]["model"] == "anthropic:claude-sonnet-5-5"
    assert rows[0]["attributes"]["model_id"] == "anthropic:claude-sonnet-5-5"


async def test_verify_budgets_are_independent_of_implement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # verify does not read [implement] for budgets: cranking [implement]'s budgets does NOT change
    # the request limit verify's payload carries.
    from centaur import config

    remote = _init_origin(tmp_path / "origin")
    server = ServerSettings(
        llm=LLMConfig(),
        implement=ImplementConfig(defaults=config.ModelConfig(request_limit=999)),
        state_dir=str(tmp_path / "state"),
    )
    settings = Settings(path=tmp_path / "config.toml", server=server)
    runner = FakeRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)
    # verify uses its OWN default (200), untouched by [implement]'s 999.
    assert runner.payloads[0]["model"]["request_limit"] == 200


async def test_verify_effort_inherits_llm_default_not_impl_reasoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _verify_settings(
        tmp_path, llm={"default_reasoning": "low"}, verify_model="anthropic:claude-sonnet-5-5"
    )
    runner = FakeRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)
    # [verify].reasoning unset -> [llm].default_reasoning; [implement].reasoning never leaks.
    assert runner.payloads[0]["model"]["thinking"] == "low"


async def test_verify_effort_uses_verify_reasoning_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _verify_settings(
        tmp_path, llm={"default_reasoning": "low"}, verify_reasoning="medium"
    )
    runner = FakeRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)
    assert runner.payloads[0]["model"]["thinking"] == "medium"


async def test_verify_effort_is_none_when_unconfigured(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)
    assert "thinking" in runner.payloads[0]["model"]
    assert runner.payloads[0]["model"]["thinking"] is None


async def test_verify_effort_is_sent_unfiltered_as_thinking(tmp_path: Path) -> None:
    # No runtime supported_effort() drop: the configured effort is the generic thinking setting.
    remote = _init_origin(tmp_path / "origin")
    settings = _verify_settings(tmp_path, verify_reasoning="max")
    runner = FakeRunner(verdict="pass")
    result = await _run(
        settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner
    )
    assert result.status == "ok"
    assert runner.payloads[0]["model"]["thinking"] == "max"


async def test_verify_turn_carries_only_the_model_descriptor(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = RecordingRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)
    assert_model_turn(runner.payloads[0], runner.turns[0], settings, "verify.verifier")
    assert runner.turns[0].model_api_key == "sk-ant-test"
    assert runner.turns[0].model_base_url is None


async def test_verify_sandbox_protocol_names_the_configured_npm_registry(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(
        tmp_path, buildenv=BuildenvConfig(npm_registry="https://npm.example.test/")
    )
    runner = RecordingRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)
    assert "npm.example.test" in runner.payloads[0]["sandbox_protocol"]


async def test_verify_derived_hosts_are_the_model_hosts_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = spy_derived_hosts(monkeypatch)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    runner = FakeRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-8", context=""), runner)
    expected = settings.model_hosts
    assert {kind for kind, _ in seen} == {"describe", "sandbox_attributes"}
    for _kind, hosts in seen:
        assert hosts == expected


# --- turn telemetry goes through toollog.record_turn_safe -----------------------------------------


async def test_verify_turn_is_written_by_record_turn_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _turn_spy import spy_record_turn_safe

    calls = spy_record_turn_safe(monkeypatch)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    inputs = VerifyInputs(target_repo=remote, task_id="task-8", context="")
    async with toollog.tool_call(settings.toollog_db, "centaur_verify"):
        await _run(settings, inputs, FakeRunner(verdict="pass"))
    assert len(calls) == 1
    assert len(_turn_rows(settings)) == 1
    attrs = calls[0]["attributes"]
    assert attrs["stage"] == "verify"
    assert attrs["task_id"] == "task-8"
    assert attrs["target_repo"] == remote
    assert attrs["verdict"] == "pass"
    assert calls[0]["sandbox"] is not None
    assert calls[0]["model"] == settings.agent_model("verify.verifier")
    assert calls[0]["retention_days"] == settings.toollog.message_retention_days


async def test_verify_sandbox_assembly_error_is_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise RuntimeError("sandbox facts broke")

    monkeypatch.setattr(toollog, "sandbox_attributes", boom)
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    inputs = VerifyInputs(target_repo=remote, task_id="task-8", context="")
    result = await _run(settings, inputs, FakeRunner(verdict="pass"))
    assert result is not None  # the verify run still returned normally
    assert _turn_rows(settings) == []


def _assert_retry_budget(payload: dict[str, Any], rc: Any) -> None:
    """The turn payload's ``model`` dict carries the resolved transient-retry policy + timeout."""
    model = payload["model"]
    assert model["model_attempts"] == rc.model_attempts
    assert model["model_backoff_seconds"] == rc.model_backoff_seconds
    assert model["timeout_seconds"] == rc.timeout_seconds


async def test_verify_payload_carries_the_model_retry_policy(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    _seed_requirements(settings, "task-6", ["criterion A"])
    runner = FakeRunner(verdict="pass")
    await _run(settings, VerifyInputs(target_repo=remote, task_id="task-6"), runner)
    _assert_retry_budget(runner.payloads[0], settings.resolved_model_config("verify.verifier"))


class CommittingRunner(FakeRunner):
    """A verify child that edits a file and runs ``git commit`` itself (verify must not commit)."""

    def run(self, turn: Any, payload: dict[str, Any], *, scratch: Path) -> AgentTurnResult:
        repo = turn.target_worktree
        (repo / "notes.txt").write_text("verify scribble\n")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "-c", "user.name=centaur-sandbox", "-c", "user.email=sandbox@centaur.invalid"]
            + ["-c", "commit.gpgsign=false", "commit", "-qm", "verify: committed"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        return super().run(turn, payload, scratch=scratch)


async def test_verify_undoes_a_commit_its_model_made(tmp_path: Path) -> None:
    # verify never commits; a commit its model makes anyway is undone after the turn (content kept),
    # so it can never be landed under the sandbox identity.
    remote = _init_origin(tmp_path / "origin")
    settings = _settings(tmp_path)
    inputs = VerifyInputs(target_repo=remote, task_id="task-5")
    session = _open_session(settings, inputs)
    head_before = workspace.session_head_sha(session.worktree)
    deps = VerifyDeps(settings=settings, runner=cast("AgentTurnRunner | None", CommittingRunner()))

    await run_verify(inputs, session, deps)

    assert workspace.session_head_sha(session.worktree) == head_before
    assert (session.worktree.path / "notes.txt").read_text() == "verify scribble\n"
    rows = _turn_rows(settings)
    assert [r["attributes"]["stray_commits"] for r in rows] == [1]
