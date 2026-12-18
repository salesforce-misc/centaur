"""Argument validation for the centaur_implement tool (the checks that run before any I/O)."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest

from _work_session import FakeOpen, install_fake_open
from centaur import plans, state, workspace
from centaur.config import ImplementConfig, LLMConfig, ServerSettings, Settings
from centaur.tools import implement as impl_tool
from centaur.workflows.implement import ImplementResultOut, ImplementState

TARGET = "git@h:a/b.git"
REPO_KEY = "a__b"


@pytest.fixture
def _settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        implement=ImplementConfig(),
        state_dir=str(tmp_path / "state"),
    )
    settings = Settings(path=tmp_path / "config.toml", server=server)
    monkeypatch.setattr(impl_tool, "load_settings", lambda: settings)
    return settings


def _seed_manifest(
    settings: Settings,
    task_id: str = "task-1",
    target_repo: str = TARGET,
    *,
    with_requirements: bool = True,
) -> None:
    """Seed the manifest and (by default) a requirements row with one AC (REQUIREMENTS gate)."""
    state.put_manifest(settings.state_db, state.Manifest(task_id=task_id, target_repo=target_repo))
    if with_requirements:
        from centaur.requirements import Requirements, assign_names

        state.put_requirements(
            settings.state_db,
            Requirements(
                task_id=task_id,
                description="Add a widget.",
                acceptance_criteria=assign_names(["widget renders"]),
            ),
        )


def _write_stored(settings: Settings, *, status: str, task_id: str = "task-1") -> None:
    """Write the canonical plan row in state.db for ``task_id`` (status draft|approved)."""
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id=task_id,
            status=status,
            content=plans.PlanContent(
                title="Add widget", executive_summary="s", details="the plan body"
            ),
        ),
    )


async def test_requires_a_manifest(_settings: Settings) -> None:
    # implement is task_id-first: without a manifest binding there is no target repo to resolve.
    with pytest.raises(ValueError, match="no manifest"):
        await impl_tool.centaur_implement(task_id="task-1", context="do it")


async def test_rejects_bad_task_id(_settings: Settings) -> None:
    with pytest.raises(ValueError, match="task_id"):
        await impl_tool.centaur_implement(task_id="has space", context="x")


async def test_requires_an_approved_plan(_settings: Settings) -> None:
    # A run is strictly plan-driven: no plan at the derived path is an error.
    _seed_manifest(_settings)
    with pytest.raises(ValueError, match="no plan for task-1"):
        await impl_tool.centaur_implement(task_id="task-1", context="do it")


async def test_missing_manifest_records_no_toollog_row(_settings: Settings) -> None:
    # @requires(MANIFEST) is OUTSIDE @trace, so a missing binding fails BEFORE the scope opens: an
    # identity precondition records no row (can't meaningfully log a row for an unbound task).
    from _toollog_read import recent_tools

    with pytest.raises(ValueError, match="no manifest"):
        await impl_tool.centaur_implement(task_id="task-1", context="do it")
    assert [r for r in recent_tools(_settings.toollog_db) if r["tool"] == "centaur_implement"] == []


async def test_unapproved_plan_records_an_error_row(_settings: Settings) -> None:
    # @requires(APPROVED_PLAN) is INSIDE @trace, so the approval gate (and implement's other
    # fallible setup) records a status=error row — the invariant implement used to hand-arrange by
    # opening the scope before its fallible setup.
    from _toollog_read import recent_tools

    _seed_manifest(_settings)
    _write_stored(_settings, status="draft")
    with pytest.raises(ValueError, match="not approved"):
        await impl_tool.centaur_implement(task_id="task-1", context="do it")
    rows = [r for r in recent_tools(_settings.toollog_db) if r["tool"] == "centaur_implement"]
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["manifest_id"] == "task-1"
    assert "not approved" in rows[0]["attributes"]["error"]
    # The repo attributes (derived at entry from the manifest) are on the error row too.
    assert rows[0]["attributes"]["repo_key"] == REPO_KEY
    assert rows[0]["attributes"]["target_repo"] == TARGET


async def test_missing_requirements_records_an_error_row(
    _settings: Settings, _stub_run: None
) -> None:
    # @requires(REQUIREMENTS) is INSIDE @trace: an approved plan with no requirements row is refused
    # with a status=error row, and the graph never runs.
    from _toollog_read import recent_tools

    _seed_manifest(_settings, with_requirements=False)
    _write_stored(_settings, status="approved")
    with pytest.raises(ValueError, match="centaur_manifest_create"):
        await impl_tool.centaur_implement(task_id="task-1", context="do it")
    rows = [r for r in recent_tools(_settings.toollog_db) if r["tool"] == "centaur_implement"]
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["manifest_id"] == "task-1"
    assert _CapturingGraph.captured is None


async def test_description_only_requirements_are_refused(
    _settings: Settings, _stub_run: None
) -> None:
    from centaur.requirements import Requirements

    _seed_manifest(_settings, with_requirements=False)
    state.put_requirements(
        _settings.state_db,
        Requirements(task_id="task-1", description="prose only", acceptance_criteria=[]),
    )
    _write_stored(_settings, status="approved")
    with pytest.raises(ValueError, match="centaur_manifest_create"):
        await impl_tool.centaur_implement(task_id="task-1")
    assert _CapturingGraph.captured is None


async def test_requirements_are_loaded_onto_the_state(_settings: Settings, _stub_run: None) -> None:
    _seed_manifest(_settings)
    _write_stored(_settings, status="approved")
    await impl_tool.centaur_implement(task_id="task-1")
    captured = _CapturingGraph.captured
    assert captured is not None
    assert captured.requirements is not None
    assert [(c.name, c.description) for c in captured.requirements.acceptance_criteria] == [
        ("AC-1", "widget renders")
    ]


class _CapturingGraph:
    """Stands in for the implement graph; records the state the tool builds and returns ``ok``."""

    captured: ImplementState | None = None

    async def run(self, *, inputs: Any, state: ImplementState, deps: Any) -> ImplementResultOut:
        _CapturingGraph.captured = state
        return ImplementResultOut(status="ok", task_id=state.task_id, branch="task-1")


@pytest.fixture
def _fake_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeOpen:
    """Stub ``workspace.open_work_session`` (the WORK_SESSION resolver's call); record its calls."""
    return install_fake_open(monkeypatch, tmp_path / "worktrees")


@pytest.fixture
def _stub_run(monkeypatch: pytest.MonkeyPatch, _fake_open: FakeOpen) -> None:
    """Stub out everything the tool does after validation so we can inspect the built state."""
    _CapturingGraph.captured = None

    class _Runner:
        def __init__(self, *_a: Any, **_k: Any) -> None: ...
        def close(self) -> None: ...

    monkeypatch.setattr(impl_tool, "AgentTurnRunner", _Runner)
    monkeypatch.setattr(impl_tool, "build_implement_graph", lambda: _CapturingGraph())
    monkeypatch.setattr(workspace, "session_lock", lambda *_a, **_k: contextlib.nullcontext())


async def test_rediscover_flows_into_state(_settings: Settings, _stub_run: None) -> None:
    _seed_manifest(_settings)
    _write_stored(_settings, status="approved")
    await impl_tool.centaur_implement(task_id="task-1", rediscover=True)
    assert _CapturingGraph.captured is not None
    assert _CapturingGraph.captured.rediscover is True
    # target_repo is resolved from the manifest, not supplied by the caller.
    assert _CapturingGraph.captured.target_repo == TARGET


async def test_rediscover_defaults_false(_settings: Settings, _stub_run: None) -> None:
    _seed_manifest(_settings)
    _write_stored(_settings, status="approved")
    await impl_tool.centaur_implement(task_id="task-1")
    assert _CapturingGraph.captured is not None
    assert _CapturingGraph.captured.rediscover is False


# ---------------------------------------------------------------------------------------
# Runner construction: egress is the model hosts
# ---------------------------------------------------------------------------------------


def _runner_capture(monkeypatch: pytest.MonkeyPatch, mod: Any) -> list[dict[str, Any]]:
    """Capture the args/kwargs ``mod`` builds its AgentTurnRunner with."""
    seen: list[dict[str, Any]] = []

    class _Runner:
        def __init__(self, *a: Any, **k: Any) -> None:
            seen.append({"args": a, "kwargs": k})

        def close(self) -> None: ...

    monkeypatch.setattr(mod, "AgentTurnRunner", _Runner)
    return seen


async def test_implement_builds_runner_with_the_model_hosts(
    _settings: Settings, monkeypatch: pytest.MonkeyPatch, _fake_open: FakeOpen
) -> None:
    _seed_manifest(_settings)
    _write_stored(_settings, status="approved")
    seen = _runner_capture(monkeypatch, impl_tool)
    monkeypatch.setattr(impl_tool, "build_implement_graph", lambda: _CapturingGraph())
    monkeypatch.setattr(workspace, "session_lock", lambda *_a, **_k: contextlib.nullcontext())
    await impl_tool.centaur_implement(task_id="task-1")
    assert len(seen) == 1
    assert seen[0]["args"] == _settings.model_hosts  # model hosts only
    # Build credentials become proxy routes at runner start, with parent-only state under state_dir.
    assert seen[0]["kwargs"]["build_state_dir"] == _settings.state_dir
    assert "credential_routes" in seen[0]["kwargs"]


async def test_verify_builds_runner_with_the_model_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.tools import verify as verify_tool
    from centaur.workflows.verify import VerifyResultOut

    server = ServerSettings(
        llm=LLMConfig(),
        implement=ImplementConfig(),
        state_dir=str(tmp_path / "state"),
    )
    settings = Settings(path=tmp_path / "config.toml", server=server)
    state.put_manifest(settings.state_db, state.Manifest(task_id="task-1", target_repo=TARGET))
    monkeypatch.setattr(verify_tool, "load_settings", lambda: settings)

    seen = _runner_capture(monkeypatch, verify_tool)
    install_fake_open(monkeypatch, tmp_path / "worktrees")
    monkeypatch.setattr(workspace, "session_lock", lambda *_a, **_k: contextlib.nullcontext())

    async def _run_verify(inputs: Any, _session: Any, _deps: Any) -> VerifyResultOut:
        return VerifyResultOut(status="pass", task_id=inputs.task_id)

    monkeypatch.setattr(verify_tool, "run_verify", _run_verify)
    await verify_tool.centaur_verify(task_id="task-1", context="x")
    assert len(seen) == 1
    assert seen[0]["args"] == settings.model_hosts  # model hosts only
    assert seen[0]["kwargs"]["build_state_dir"] == settings.state_dir
    assert "credential_routes" in seen[0]["kwargs"]


# ---------------------------------------------------------------------------------------
# The work session and its lock come from @requires(WORK_SESSION)
# ---------------------------------------------------------------------------------------


async def test_graph_runs_on_the_session_the_decorator_opened(
    _settings: Settings, _stub_run: None, _fake_open: FakeOpen
) -> None:
    _seed_manifest(_settings)
    state.put_manifest(
        _settings.state_db,
        state.Manifest(task_id="task-1", target_repo=TARGET, target_branch="release"),
    )
    _write_stored(_settings, status="approved")
    await impl_tool.centaur_implement(task_id="task-1")

    # One open, on the manifest's repo, with the manifest's pinned target_branch as the base.
    assert _fake_open.calls == [{"remote": TARGET, "task_id": "task-1", "base": "release"}]
    captured = _CapturingGraph.captured
    assert captured is not None
    assert captured.session is _fake_open.sessions[0]
    assert captured.plan is not None and captured.plan.title == "Add widget"


async def test_graph_runs_while_the_session_lock_is_held(
    _settings: Settings, monkeypatch: pytest.MonkeyPatch, _fake_open: FakeOpen
) -> None:
    _seed_manifest(_settings)
    _write_stored(_settings, status="approved")
    probes: list[str] = []

    class _Runner:
        def __init__(self, *_a: Any, **_k: Any) -> None: ...
        def close(self) -> None: ...

    class _ProbingGraph:
        async def run(self, *, inputs: Any, state: ImplementState, deps: Any) -> Any:
            with pytest.raises(workspace.SessionBusyError):
                with workspace.session_lock(_settings.state_dir / "locks", "task-1"):
                    pass
            probes.append("busy")
            return ImplementResultOut(status="ok", task_id=state.task_id, branch="task-1")

    monkeypatch.setattr(impl_tool, "AgentTurnRunner", _Runner)
    monkeypatch.setattr(impl_tool, "build_implement_graph", lambda: _ProbingGraph())
    await impl_tool.centaur_implement(task_id="task-1")
    assert probes == ["busy"]
    # Released on exit: a later run can take it.
    with workspace.session_lock(_settings.state_dir / "locks", "task-1"):
        pass


async def test_busy_session_lock_records_an_error_row(
    _settings: Settings, monkeypatch: pytest.MonkeyPatch, _fake_open: FakeOpen
) -> None:
    from _toollog_read import recent_tools

    _seed_manifest(_settings)
    _write_stored(_settings, status="approved")
    _CapturingGraph.captured = None
    monkeypatch.setattr(impl_tool, "build_implement_graph", lambda: _CapturingGraph())
    with workspace.session_lock(_settings.state_dir / "locks", "task-1"):
        with pytest.raises(workspace.SessionBusyError, match="a run is already active"):
            await impl_tool.centaur_implement(task_id="task-1")
    rows = [r for r in recent_tools(_settings.toollog_db) if r["tool"] == "centaur_implement"]
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["manifest_id"] == "task-1"
    assert _fake_open.calls == []
    assert _CapturingGraph.captured is None
