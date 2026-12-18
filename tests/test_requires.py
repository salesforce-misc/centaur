"""Tests for the ``@requires(...)`` precondition decorator (``src/centaur/tools/_requires.py``).

``@requires`` resolves resources BEFORE a tool body runs and injects them through typed accessors
(``current_manifest`` / ``current_plan`` / ``current_requirements`` / ``current_session``):
MANIFEST / ACTIVE_MANIFEST (the manifest row), APPROVED_PLAN (the typed plan), REQUIREMENTS (the
requirements row), SESSION_LOCK (the task's flock, held for the body) and WORK_SESSION (the opened
work session; depends on ACTIVE_MANIFEST and SESSION_LOCK). Dependencies resolve once, in order,
and tear down in reverse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from centaur import plans, state
from centaur.config import LLMConfig, ServerSettings, Settings
from centaur.plans import PlanContent
from centaur.tools import _requires
from centaur.tools._requires import Resource, load_approved_plan, require_manifest, requires

TARGET = "git@github.com:acme/foo.git"
REPO_KEY = "acme__foo"

# The settings the module-level ``load_settings`` returns (set per test); @requires resolves it from
# the wrapped function's module globals, so the decorated tools below live here beside it.
_CURRENT: Settings | None = None


def load_settings() -> Settings:
    assert _CURRENT is not None
    return _CURRENT


def _settings(tmp_path: Path) -> Settings:
    server = ServerSettings(llm=LLMConfig(), state_dir=str(tmp_path / "state"))
    return Settings(path=tmp_path / "config.toml", server=server)


def _seed_manifest(settings: Settings, task_id: str = "task-1") -> None:
    state.put_manifest(settings.state_db, state.Manifest(task_id=task_id, target_repo=TARGET))


def _write_plan(settings: Settings, *, status: str, task_id: str = "task-1") -> None:
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id=task_id,
            status=status,
            content=PlanContent(title="t", executive_summary="s", details="d"),
        ),
    )


@pytest.fixture(autouse=True)
def _reset() -> Any:
    global _CURRENT
    _CURRENT = None
    yield
    _CURRENT = None


# --- the decorated tools under test (module-level, beside load_settings) --------------------------


@requires(Resource.MANIFEST)
async def _needs_manifest(task_id: str) -> str:
    return "ran"


@requires(Resource.APPROVED_PLAN)
async def _needs_approved_plan(task_id: str) -> str:
    return "ran"


@requires(Resource.MANIFEST, Resource.APPROVED_PLAN)
async def _needs_both(task_id: str) -> str:
    return "ran"


# --- MANIFEST validator ---------------------------------------------------------------------------


async def test_requires_manifest_passes_when_present(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    assert await _needs_manifest(task_id="task-1") == "ran"


async def test_requires_manifest_raises_when_absent(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = _settings(tmp_path)
    with pytest.raises(ValueError, match="no manifest for task-1"):
        await _needs_manifest(task_id="task-1")


async def test_requires_manifest_message_names_how_to_create_it(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = _settings(tmp_path)
    with pytest.raises(ValueError, match="centaur_manifest_create"):
        await _needs_manifest(task_id="task-1")


async def test_requires_rejects_bad_task_id_shape(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = _settings(tmp_path)
    # The validator checks the task-id shape first (the safe-token error, as the tools did).
    with pytest.raises(ValueError, match="safe branch/path token"):
        await _needs_manifest(task_id="has space")


# --- APPROVED_PLAN validator ----------------------------------------------------------------------


async def test_requires_approved_plan_passes_when_approved(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    _write_plan(settings, status="approved")
    assert await _needs_approved_plan(task_id="task-1") == "ran"


async def test_requires_approved_plan_raises_when_unapproved(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    _write_plan(settings, status="draft")
    with pytest.raises(ValueError, match="not approved"):
        await _needs_approved_plan(task_id="task-1")


async def test_requires_approved_plan_raises_when_missing(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    with pytest.raises(ValueError, match="no plan for task-1"):
        await _needs_approved_plan(task_id="task-1")


async def test_requires_approved_plan_needs_the_manifest_first(tmp_path: Path) -> None:
    # APPROVED_PLAN resolves repo_key via the manifest, so a missing manifest fails there first.
    global _CURRENT
    _CURRENT = _settings(tmp_path)
    with pytest.raises(ValueError, match="no manifest"):
        await _needs_approved_plan(task_id="task-1")


async def test_requires_validates_in_declared_order(tmp_path: Path) -> None:
    # MANIFEST then APPROVED_PLAN: with a manifest but no plan, MANIFEST passes and APPROVED_PLAN is
    # the one that raises (the order the stacked precondition expresses).
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    with pytest.raises(ValueError, match="no plan for task-1"):
        await _needs_both(task_id="task-1")


def test_resource_vocabulary_is_the_six_resources() -> None:
    assert {r.name for r in Resource} == {
        "MANIFEST",
        "ACTIVE_MANIFEST",
        "APPROVED_PLAN",
        "REQUIREMENTS",
        "SESSION_LOCK",
        "WORK_SESSION",
    }


# --- shared validators are directly usable --------------------------------------------------------


def test_require_manifest_returns_the_row(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _seed_manifest(settings)
    row = require_manifest(settings, "task-1")
    assert row.task_id == "task-1"
    assert row.target_repo == TARGET
    assert row.repo_key == REPO_KEY


def test_load_approved_plan_returns_typed_content(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_plan(settings, status="approved")
    content = load_approved_plan(settings, "task-1")
    assert isinstance(content, PlanContent)
    assert content.title == "t"


def test_load_approved_plan_reads_the_db_row(tmp_path: Path) -> None:
    # The approval gate reads the state.db plan row, not a file; a draft row is refused.
    settings = _settings(tmp_path)
    _write_plan(settings, status="draft")
    with pytest.raises(ValueError, match="not approved"):
        load_approved_plan(settings, "task-1")
    # No row at all -> "no plan".
    with pytest.raises(ValueError, match="no plan for task-2"):
        load_approved_plan(settings, "task-2")


async def test_requires_propagates_a_settings_load_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Config is mandatory: a settings-load failure fails the tool before its body runs (otherwise
    # a body that never loads settings itself, like abandon, would succeed with no config).
    from centaur.config import ConfigError

    ran: list[str] = []

    @requires(Resource.MANIFEST)
    async def body(task_id: str) -> str:
        ran.append(task_id)
        return "ran"

    def raiser() -> Settings:
        raise ConfigError("no centaur config at /x; run `centaur configure ...`")

    monkeypatch.setattr(_requires, "resolve_load_settings", lambda _fn: raiser)
    with pytest.raises(ConfigError, match="centaur configure"):
        await body(task_id="task-1")
    assert ran == []


# --- REQUIREMENTS (a requirements row with at least one AC) --------------------------------------


async def _needs_requirements(task_id: str) -> str:
    # Decorated lazily so an absent Resource.REQUIREMENTS fails each test, not collection.
    @requires(Resource.REQUIREMENTS)
    async def inner(task_id: str) -> str:
        return "ran"

    return await inner(task_id=task_id)


def _write_requirements(
    settings: Settings, *, criteria: list[str], description: str = "d", task_id: str = "task-1"
) -> None:
    from centaur.requirements import Requirements, assign_names

    state.put_requirements(
        settings.state_db,
        Requirements(
            task_id=task_id,
            description=description,
            acceptance_criteria=assign_names(criteria),
        ),
    )


async def test_requirements_passes_with_at_least_one_ac(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = _settings(tmp_path)
    _seed_manifest(_CURRENT)
    _write_requirements(_CURRENT, criteria=["it works"])
    assert await _needs_requirements(task_id="task-1") == "ran"
    row = _requires.require_requirements(_CURRENT, "task-1")
    assert [c.name for c in row.acceptance_criteria] == ["AC-1"]


async def test_requirements_missing_row_raises_actionable_error(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = _settings(tmp_path)
    _seed_manifest(_CURRENT)
    with pytest.raises(ValueError, match="centaur_manifest_create"):
        await _needs_requirements(task_id="task-1")
    with pytest.raises(ValueError, match="acceptance_criteria"):
        _requires.require_requirements(_CURRENT, "task-1")


async def test_requirements_description_only_row_raises(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = _settings(tmp_path)
    _seed_manifest(_CURRENT)
    _write_requirements(_CURRENT, criteria=[], description="prose only")
    with pytest.raises(ValueError, match="centaur_manifest_create"):
        await _needs_requirements(task_id="task-1")


# --- resolve-and-inject: the body reads resolved values through typed accessors ------------------
#
# The decorated bodies below are built inside each test (not at module level), so a missing
# resource or accessor fails that test rather than collection.


def _write_reqs(settings: Settings, task_id: str = "task-1") -> None:
    _write_requirements(settings, criteria=["it works"], task_id=task_id)


async def test_manifest_is_injected_into_the_body(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)

    @requires(Resource.MANIFEST)
    async def body(task_id: str) -> state.Manifest:
        return _requires.current_manifest()

    got = await body(task_id="task-1")
    assert got.task_id == "task-1"
    assert got.target_repo == TARGET


async def test_active_manifest_is_injected_into_the_body(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)

    @requires(Resource.ACTIVE_MANIFEST)
    async def body(task_id: str) -> state.Manifest:
        return _requires.current_manifest()

    got = await body(task_id="task-1")
    assert (got.task_id, got.target_repo) == ("task-1", TARGET)


async def test_active_manifest_refuses_an_abandoned_task(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    state.abandon_manifest(settings.state_db, "task-1")
    ran: list[str] = []

    @requires(Resource.ACTIVE_MANIFEST)
    async def body(task_id: str) -> str:
        ran.append(task_id)
        return "ran"

    with pytest.raises(state.TaskAbandonedError):
        await body(task_id="task-1")
    assert ran == []


async def test_approved_plan_is_injected_as_typed_content(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    _write_plan(settings, status="approved")

    @requires(Resource.APPROVED_PLAN)
    async def body(task_id: str) -> PlanContent:
        return _requires.current_plan()

    got = await body(task_id="task-1")
    assert isinstance(got, PlanContent)
    assert got.title == "t"


async def test_requirements_are_injected_into_the_body(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    _write_reqs(settings)

    @requires(Resource.REQUIREMENTS)
    async def body(task_id: str) -> Any:
        return _requires.current_requirements()

    got = await body(task_id="task-1")
    assert got.task_id == "task-1"
    assert [(c.name, c.description) for c in got.acceptance_criteria] == [("AC-1", "it works")]


async def test_accessor_for_an_undeclared_resource_raises_naming_it(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)

    @requires(Resource.MANIFEST)
    async def body(task_id: str) -> object:
        return _requires.current_plan()

    with pytest.raises(RuntimeError, match="APPROVED_PLAN"):
        await body(task_id="task-1")


def test_accessor_outside_any_requires_scope_raises() -> None:
    with pytest.raises(RuntimeError, match="MANIFEST"):
        _requires.current_manifest()
    with pytest.raises(RuntimeError, match="WORK_SESSION"):
        _requires.current_session()


async def test_injected_values_do_not_leak_past_the_body(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)

    @requires(Resource.MANIFEST)
    async def body(task_id: str) -> str:
        return _requires.current_manifest().task_id

    assert await body(task_id="task-1") == "task-1"
    with pytest.raises(RuntimeError):
        _requires.current_manifest()


async def test_requires_keeps_the_wrapped_signature(tmp_path: Path) -> None:
    # Injection never touches the signature, so the FastMCP tool schemas cannot change.
    import inspect

    async def raw(task_id: str, context: str = "") -> str:
        return "ran"

    wrapped = requires(Resource.MANIFEST, Resource.SESSION_LOCK)(raw)
    assert inspect.signature(wrapped) == inspect.signature(raw)


async def test_implement_style_stack_reads_the_manifest_row_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    _write_plan(settings, status="approved")
    reads: list[str] = []
    real_get = state.get_manifest

    def counting_get(db: Path, task_id: str) -> state.Manifest | None:
        reads.append(task_id)
        return real_get(db, task_id)

    monkeypatch.setattr(state, "get_manifest", counting_get)

    @requires(Resource.ACTIVE_MANIFEST)
    @requires(Resource.APPROVED_PLAN)
    async def body(task_id: str) -> tuple[state.Manifest, PlanContent]:
        return _requires.current_manifest(), _requires.current_plan()

    manifest, plan = await body(task_id="task-1")
    assert manifest.target_repo == TARGET
    assert plan.title == "t"
    assert reads == ["task-1"]


async def test_approved_plan_alone_still_reports_a_missing_manifest_then_a_draft(
    tmp_path: Path,
) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)

    @requires(Resource.APPROVED_PLAN)
    async def body(task_id: str) -> PlanContent:
        return _requires.current_plan()

    with pytest.raises(ValueError, match="no manifest for task-1"):
        await body(task_id="task-1")
    _seed_manifest(settings)
    _write_plan(settings, status="draft")
    with pytest.raises(ValueError, match="not approved"):
        await body(task_id="task-1")


# --- SESSION_LOCK: the task's flock, held for the whole body -------------------------------------


def _locks(settings: Settings) -> Path:
    return settings.state_dir / "locks"


async def test_session_lock_is_held_while_the_body_runs(tmp_path: Path) -> None:
    from centaur import workspace

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    seen: list[str] = []

    @requires(Resource.SESSION_LOCK)
    async def body(task_id: str) -> str:
        with pytest.raises(workspace.SessionBusyError, match="already active"):
            with workspace.session_lock(_locks(settings), "task-1"):
                pass
        seen.append("busy")
        # Another task's lock is unaffected.
        with workspace.session_lock(_locks(settings), "task-2"):
            seen.append("other")
        return "ran"

    assert await body(task_id="task-1") == "ran"
    assert seen == ["busy", "other"]


async def test_session_lock_is_released_after_the_body_returns(tmp_path: Path) -> None:
    from centaur import workspace

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)

    @requires(Resource.SESSION_LOCK)
    async def body(task_id: str) -> str:
        return "ran"

    assert await body(task_id="task-1") == "ran"
    with workspace.session_lock(_locks(settings), "task-1"):
        pass


async def test_session_lock_is_released_after_the_body_raises(tmp_path: Path) -> None:
    from centaur import workspace

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)

    @requires(Resource.SESSION_LOCK)
    async def body(task_id: str) -> str:
        raise RuntimeError("body failed")

    with pytest.raises(RuntimeError, match="body failed"):
        await body(task_id="task-1")
    with workspace.session_lock(_locks(settings), "task-1"):
        pass


async def test_session_lock_busy_fails_fast_and_the_body_never_runs(tmp_path: Path) -> None:
    from centaur import workspace

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    ran: list[str] = []

    @requires(Resource.SESSION_LOCK)
    async def body(task_id: str) -> str:
        ran.append(task_id)
        return "ran"

    with workspace.session_lock(_locks(settings), "task-1"):
        with pytest.raises(workspace.SessionBusyError, match="a run is already active"):
            await body(task_id="task-1")
    assert ran == []


# --- WORK_SESSION: ACTIVE_MANIFEST -> SESSION_LOCK -> open the session ----------------------------


def _recording_lock(monkeypatch: pytest.MonkeyPatch, events: list[str]) -> None:
    import contextlib
    from collections.abc import Iterator

    from centaur import workspace

    @contextlib.contextmanager
    def fake_lock(_locks_dir: Path, task_id: str) -> Iterator[None]:
        events.append(f"lock:{task_id}")
        try:
            yield
        finally:
            events.append(f"unlock:{task_id}")

    monkeypatch.setattr(workspace, "session_lock", fake_lock)


async def test_work_session_takes_the_lock_before_opening_and_releases_after_the_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _work_session import install_fake_open

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    events: list[str] = []
    _recording_lock(monkeypatch, events)
    fake = install_fake_open(monkeypatch, tmp_path / "wt", events=events)

    @requires(Resource.WORK_SESSION)
    async def body(task_id: str) -> Any:
        events.append("body")
        return _requires.current_session()

    session = await body(task_id="task-1")
    assert events == ["lock:task-1", "open", "body", "unlock:task-1"]
    assert session is fake.sessions[0]
    assert fake.calls == [{"remote": TARGET, "task_id": "task-1", "base": None}]


async def test_work_session_opens_with_the_parent_owned_gitdirs_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The session git dir lives under the parent's state dir, never under the worktrees dir.
    from _work_session import install_fake_open

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    fake = install_fake_open(monkeypatch, tmp_path / "wt")

    @requires(Resource.WORK_SESSION)
    async def body(task_id: str) -> Any:
        return _requires.current_session()

    await body(task_id="task-1")
    assert fake.gitdirs == [settings.gitdirs_dir]
    assert settings.gitdirs_dir == settings.state_dir / "gitdirs"
    assert not settings.gitdirs_dir.is_relative_to(settings.worktrees_dir)


async def test_work_session_pin_base_uses_the_manifest_target_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _work_session import install_fake_open

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    state.put_manifest(
        settings.state_db,
        state.Manifest(task_id="task-1", target_repo=TARGET, target_branch="release"),
    )
    _recording_lock(monkeypatch, [])
    fake = install_fake_open(monkeypatch, tmp_path / "wt")

    @requires(Resource.WORK_SESSION, pin_base=True)
    async def pinned(task_id: str) -> str:
        return "ran"

    @requires(Resource.WORK_SESSION)
    async def unpinned(task_id: str) -> str:
        return "ran"

    await pinned(task_id="task-1")
    await unpinned(task_id="task-1")
    assert [c["base"] for c in fake.calls] == ["release", None]


async def test_work_session_open_failure_releases_the_lock_and_skips_the_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur import workspace

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    ran: list[str] = []

    def broken_open(*_a: object, **_k: object) -> workspace.WorkSession:
        raise workspace.GitError("mirror sync failed")

    monkeypatch.setattr(workspace, "open_work_session", broken_open)

    @requires(Resource.WORK_SESSION)
    async def body(task_id: str) -> str:
        ran.append(task_id)
        return "ran"

    with pytest.raises(workspace.GitError, match="mirror sync failed"):
        await body(task_id="task-1")
    assert ran == []
    # The real flock taken before the failed open was released.
    with workspace.session_lock(_locks(settings), "task-1"):
        pass


async def test_work_session_busy_lock_never_opens_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _work_session import install_fake_open
    from centaur import workspace

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    fake = install_fake_open(monkeypatch, tmp_path / "wt")
    ran: list[str] = []

    @requires(Resource.WORK_SESSION)
    async def body(task_id: str) -> str:
        ran.append(task_id)
        return "ran"

    with workspace.session_lock(_locks(settings), "task-1"):
        with pytest.raises(workspace.SessionBusyError, match="a run is already active"):
            await body(task_id="task-1")
    assert fake.calls == []
    assert ran == []


async def test_work_session_refuses_a_missing_manifest_before_locking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _work_session import install_fake_open

    global _CURRENT
    _CURRENT = _settings(tmp_path)
    events: list[str] = []
    _recording_lock(monkeypatch, events)
    fake = install_fake_open(monkeypatch, tmp_path / "wt", events=events)

    @requires(Resource.WORK_SESSION)
    async def body(task_id: str) -> str:
        return "ran"

    with pytest.raises(ValueError, match="no manifest for task-1"):
        await body(task_id="task-1")
    assert events == []
    assert fake.calls == []


async def test_stacked_lock_and_work_session_resolve_the_lock_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Outer SESSION_LOCK + inner WORK_SESSION (which depends on it): the real flock is taken once,
    # so the stack does not trip over its own lock.
    from _work_session import install_fake_open

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    fake = install_fake_open(monkeypatch, tmp_path / "wt")

    @requires(Resource.SESSION_LOCK)
    @requires(Resource.WORK_SESSION)
    async def body(task_id: str) -> Any:
        return _requires.current_session()

    session = await body(task_id="task-1")
    assert session is fake.sessions[0]
    assert len(fake.calls) == 1


async def test_stacked_active_manifest_and_work_session_read_and_open_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _work_session import install_fake_open

    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    _seed_manifest(settings)
    events: list[str] = []
    _recording_lock(monkeypatch, events)
    fake = install_fake_open(monkeypatch, tmp_path / "wt", events=events)
    reads: list[str] = []
    real_get = state.get_manifest

    def counting_get(db: Path, task_id: str) -> state.Manifest | None:
        reads.append(task_id)
        return real_get(db, task_id)

    monkeypatch.setattr(state, "get_manifest", counting_get)

    @requires(Resource.ACTIVE_MANIFEST)
    @requires(Resource.WORK_SESSION, Resource.SESSION_LOCK)
    @requires(Resource.WORK_SESSION)
    async def body(task_id: str) -> Any:
        return _requires.current_session()

    await body(task_id="task-1")
    assert reads == ["task-1"]
    assert events == ["lock:task-1", "open", "unlock:task-1"]
    assert len(fake.calls) == 1
