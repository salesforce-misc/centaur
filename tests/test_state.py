"""Tests for the durable ``state.db`` store (``src/centaur/state.py``).

Four tables: ``manifest`` (PK ``task_id``, canonical identity + the fixed ``base_sha`` pin),
``repo_guide`` (PK ``repo_key``, the per-repo build/test guide cache), and ``plan`` (PK
``task_id``, the canonical implementation plan + its approval gate), and ``requirements`` (PK
``task_id``, the authoritative description + typed acceptance criteria). Writes are authoritative
(retried, fatal on exhaustion); a read of a missing row returns None (the caller decides).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from centaur import plans, state
from centaur.agents.implement.types import CheckTarget, RepoGuide


def test_fresh_db_has_the_four_tables_with_expected_columns(tmp_path: Path) -> None:
    from sqlalchemy import inspect, text

    db = tmp_path / "state.db"
    engine = state.open_db(db)
    insp = inspect(engine)
    assert {"manifest", "repo_guide", "plan", "requirements"} <= set(insp.get_table_names())

    manifest_cols = {c["name"] for c in insp.get_columns("manifest")}
    assert manifest_cols == {
        "task_id",
        "target_repo",
        "target_branch",
        "base_sha",
        "pr_base_repo",
        "abandoned_at",
        "created",
        "modified",
    }

    guide_cols = {c["name"] for c in insp.get_columns("repo_guide")}
    assert guide_cols == {"repo_key", "guide", "created", "modified"}

    plan_cols = {c["name"] for c in insp.get_columns("plan")}
    assert plan_cols == {
        "task_id",
        "content",
        "status",
        "target_branch",
        "plan_commit",
        "unresolved_review",
        "author",
        "created",
        "modified",
    }

    requirements_cols = {c["name"] for c in insp.get_columns("requirements")}
    assert requirements_cols == {
        "task_id",
        "description",
        "acceptance_criteria",
        "max_ac",
        "created",
        "modified",
    }

    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA user_version")).scalar() == 1


def test_open_db_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    assert state.open_db(db) is state.open_db(db)


def test_put_then_get_manifest_round_trips(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    stored = state.put_manifest(
        db,
        state.Manifest(
            task_id="task-1",
            target_repo="git@github.com:acme/foo.git",
            target_branch="main",
            base_sha="abc123",
        ),
    )
    assert stored.created and stored.modified  # stamped on write
    loaded = state.get_manifest(db, "task-1")
    assert loaded is not None
    assert loaded.task_id == "task-1"
    assert loaded.base_sha == "abc123"
    assert loaded.target_branch == "main"
    # Derived, not stored.
    assert loaded.repo_key == "acme__foo"
    assert loaded.branch == "task-1"


def test_get_manifest_is_none_when_absent(tmp_path: Path) -> None:
    assert state.get_manifest(tmp_path / "state.db", "missing-task") is None
    assert state.get_manifest(tmp_path / "nope.db", "task-1") is None


def test_put_manifest_upsert_preserves_created(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    first = state.put_manifest(db, state.Manifest(task_id="task-1", target_repo="git@h:a/b.git"))
    state.put_manifest(
        db, state.Manifest(task_id="task-1", target_repo="git@h:a/b.git", base_sha="deadbeef")
    )
    loaded = state.get_manifest(db, "task-1")
    assert loaded is not None
    # created is set once (the upsert never overwrites it); base_sha updates.
    assert loaded.created == first.created
    assert loaded.base_sha == "deadbeef"


def test_put_manifest_rejects_rebinding_to_a_different_repo(tmp_path: Path) -> None:
    # The task_id -> repo binding is immutable. Rebinding to a DIFFERENT repo would
    # strand the pinned base_sha + approved plan against a repo they do not belong to.
    db = tmp_path / "state.db"
    state.put_manifest(
        db, state.Manifest(task_id="task-1", target_repo="git@h:a/b.git", base_sha="deadbeef")
    )
    with pytest.raises(state.StateError, match="already bound"):
        state.put_manifest(db, state.Manifest(task_id="task-1", target_repo="git@h:a/other.git"))
    # The original binding + pin are untouched.
    loaded = state.get_manifest(db, "task-1")
    assert loaded is not None
    assert loaded.repo_key == state.Manifest(task_id="task-1", target_repo="git@h:a/b.git").repo_key
    assert loaded.base_sha == "deadbeef"


def test_put_manifest_allows_same_repo_different_url_spelling(tmp_path: Path) -> None:
    # Equivalence is by repo_key (repo_name-normalized), so a differing URL spelling of the SAME
    # repo is NOT a rebind and is allowed.
    db = tmp_path / "state.db"
    state.put_manifest(db, state.Manifest(task_id="task-1", target_repo="git@h:a/b.git"))
    # Same org/repo tail -> same repo_key -> allowed.
    state.put_manifest(db, state.Manifest(task_id="task-1", target_repo="https://h/a/b.git"))
    loaded = state.get_manifest(db, "task-1")
    assert loaded is not None


FORK = "git@github.com:forker/foo.git"
OVERRIDE = "git@github.com:upstream-org/foo.git"


def test_manifest_pr_base_repo_defaults_empty_and_round_trips(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    assert state.Manifest(task_id="task-1", target_repo=FORK).pr_base_repo == ""
    state.put_manifest(
        db, state.Manifest(task_id="task-1", target_repo=FORK, pr_base_repo=OVERRIDE)
    )
    loaded = state.get_manifest(db, "task-1")
    assert loaded is not None
    assert loaded.pr_base_repo == OVERRIDE
    assert [m.pr_base_repo for m in state.list_manifests(db)] == [OVERRIDE]


@pytest.mark.parametrize("override", [OVERRIDE, "origin"])
def test_put_manifest_empty_pr_base_repo_keeps_the_stored_override(
    tmp_path: Path, override: str
) -> None:
    db = tmp_path / "state.db"
    state.put_manifest(
        db, state.Manifest(task_id="task-1", target_repo=FORK, pr_base_repo=override)
    )
    # An empty override (open_work_session) keeps the stored one, and the RETURNED
    # row carries it too (open_work_session hands that row to land).
    returned = state.put_manifest(
        db, state.Manifest(task_id="task-1", target_repo=FORK, base_sha="abc")
    )
    assert returned.pr_base_repo == override
    loaded = state.get_manifest(db, "task-1")
    assert loaded is not None and loaded.pr_base_repo == override and loaded.base_sha == "abc"
    # A non-empty value overwrites.
    corrected = "git@github.com:other-upstream/foo.git"
    state.put_manifest(
        db, state.Manifest(task_id="task-1", target_repo=FORK, pr_base_repo=corrected)
    )
    loaded = state.get_manifest(db, "task-1")
    assert loaded is not None and loaded.pr_base_repo == corrected


def test_pre_existing_db_without_pr_base_repo_column_reconciles_to_empty(tmp_path: Path) -> None:
    # A version 1 DB created before the column existed: the additive reconcile adds it on open
    # (no SCHEMA_VERSION bump, no migration step) and existing rows read back as "".
    import sqlalchemy as sa

    db = tmp_path / "state.db"
    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    with eng.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE manifest (task_id TEXT PRIMARY KEY, target_repo TEXT NOT NULL, "
            "target_branch TEXT NOT NULL, base_sha TEXT NOT NULL, "
            "abandoned_at TEXT NOT NULL DEFAULT '', created TEXT NOT NULL, modified TEXT NOT NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE repo_guide (repo_key TEXT PRIMARY KEY, guide TEXT NOT NULL, "
            "created TEXT NOT NULL, modified TEXT NOT NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE plan (task_id TEXT PRIMARY KEY, content TEXT NOT NULL, "
            "status TEXT NOT NULL, target_branch TEXT NOT NULL, plan_commit TEXT NOT NULL, "
            "unresolved_review TEXT NOT NULL, author TEXT NOT NULL, created TEXT NOT NULL, "
            "modified TEXT NOT NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE requirements (task_id TEXT PRIMARY KEY, description TEXT NOT NULL, "
            "acceptance_criteria TEXT NOT NULL, max_ac INTEGER NOT NULL, created TEXT NOT NULL, "
            "modified TEXT NOT NULL)"
        )
        conn.exec_driver_sql(
            "INSERT INTO manifest (task_id, target_repo, target_branch, base_sha, created, "
            "modified) VALUES ('task-mig', 'git@h:a/b.git', 'main', 'abc', '2026-01-01', "
            "'2026-01-01')"
        )
        conn.exec_driver_sql("PRAGMA user_version = 1")
    eng.dispose()
    state._engines.clear()

    engine = state.open_db(db)
    cols = {c["name"] for c in sa.inspect(engine).get_columns("manifest")}
    assert "pr_base_repo" in cols
    with engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA user_version").scalar() == 1
    loaded = state.get_manifest(db, "task-mig")
    assert loaded is not None and loaded.pr_base_repo == ""
    assert (loaded.target_repo, loaded.target_branch, loaded.base_sha) == (
        "git@h:a/b.git",
        "main",
        "abc",
    )
    state._engines.clear()


def test_list_manifests_newest_created_first(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    state.put_manifest(db, state.Manifest(task_id="task-1", target_repo="r1", created="1"))
    state.put_manifest(db, state.Manifest(task_id="task-2", target_repo="r2", created="2"))
    rows = state.list_manifests(db)
    assert [r.task_id for r in rows] == ["task-2", "task-1"]


def test_list_manifests_empty_without_db(tmp_path: Path) -> None:
    assert state.list_manifests(tmp_path / "nope.db") == []


def _guide() -> RepoGuide:
    return RepoGuide(
        summary="python via uv",
        targets=[
            CheckTarget(name="unit", kind="test", command="uv run pytest -q", setup=["uv sync"])
        ],
    )


def test_put_then_get_repo_guide_round_trips(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    state.put_repo_guide(db, "acme__foo", _guide())
    loaded = state.get_repo_guide(db, "acme__foo")
    assert loaded is not None
    assert loaded.targets[0].command == "uv run pytest -q"
    assert loaded.targets[0].setup == ["uv sync"]


def test_get_repo_guide_tolerates_a_cached_row_with_java_release(tmp_path: Path) -> None:
    # A guide cached before RepoGuide.java_release was removed still loads (the key is ignored).
    import json
    import sqlite3

    db = tmp_path / "state.db"
    state.put_repo_guide(db, "acme__foo", _guide())
    stale = {**_guide().model_dump(), "java_release": 17}
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE repo_guide SET guide = ? WHERE repo_key = ?", (json.dumps(stale), "acme__foo")
        )
    loaded = state.get_repo_guide(db, "acme__foo")
    assert loaded is not None
    assert loaded.targets[0].command == "uv run pytest -q"
    assert "java_release" not in loaded.model_dump()


def test_get_repo_guide_is_none_when_absent_or_no_db(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    state.open_db(db)
    assert state.get_repo_guide(db, "never-saved") is None
    assert state.get_repo_guide(tmp_path / "nope.db", "acme__foo") is None


def test_put_repo_guide_upsert_overwrites(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    state.put_repo_guide(db, "acme__foo", RepoGuide(summary="old"))
    state.put_repo_guide(db, "acme__foo", _guide())
    loaded = state.get_repo_guide(db, "acme__foo")
    assert loaded is not None
    assert loaded.targets[0].command == "uv run pytest -q"


# --- plan ----------------------------------------------------------------------------------------


def _stored_plan(**overrides: object) -> plans.StoredPlan:
    fields: dict[str, object] = {
        "task_id": "task-1",
        "target_branch": "main",
        "status": plans.PLAN_STATUS_DRAFT,
        "plan_commit": "abc1234",
        "content": plans.PlanContent(
            title="Add widget",
            executive_summary="s",
            details="the plan body",
            test_plan=["widget works"],
        ),
    }
    fields.update(overrides)
    return plans.StoredPlan(**fields)


def test_put_then_get_plan_round_trips(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    stored = state.put_plan(db, _stored_plan())
    assert stored.created and stored.modified  # stamped on write
    loaded = state.get_plan(db, "task-1")
    assert loaded is not None
    assert loaded.task_id == "task-1"
    assert loaded.status == plans.PLAN_STATUS_DRAFT
    assert loaded.target_branch == "main"
    assert loaded.plan_commit == "abc1234"
    assert loaded.content.title == "Add widget"
    assert loaded.content.test_plan == ["widget works"]


def test_get_plan_is_none_when_absent_or_no_db(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    state.open_db(db)
    assert state.get_plan(db, "missing-task") is None
    assert state.get_plan(tmp_path / "nope.db", "task-1") is None


def test_put_plan_upsert_preserves_created_and_flips_status(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    first = state.put_plan(db, _stored_plan())
    # Approve is a flip on the SAME row as the content it approves (they cannot desync).
    loaded = state.get_plan(db, "task-1")
    assert loaded is not None
    state.put_plan(db, loaded.model_copy(update={"status": plans.PLAN_STATUS_APPROVED}))
    after = state.get_plan(db, "task-1")
    assert after is not None
    assert after.created == first.created  # created is set once
    assert after.approved is True
    assert after.content.title == "Add widget"  # content carried through the approve flip


def test_put_plan_round_trips_unresolved_review(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    finding = plans.PlanReviewFinding(
        observation="missing retry", suggestion="add backoff", location="app.py"
    )
    state.put_plan(db, _stored_plan(unresolved_review=[finding]))
    loaded = state.get_plan(db, "task-1")
    assert loaded is not None
    assert len(loaded.unresolved_review) == 1
    assert loaded.unresolved_review[0].observation == "missing retry"
    assert loaded.unresolved_review[0].location == "app.py"


def test_plan_write_is_authoritative_and_raises_on_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(state, "_RETRY_SLEEP_S", 0.0)

    def boom(_path: Path) -> object:
        raise RuntimeError("db down")

    monkeypatch.setattr(state, "open_db", boom)
    with pytest.raises(state.StateError, match="state.db write failed"):
        state.put_plan(tmp_path / "state.db", _stored_plan())


@pytest.mark.parametrize("stamp", [4, 99])
def test_newer_than_code_version_recreates_the_db(tmp_path: Path, stamp: int) -> None:
    # A file stamped NEWER than the code is deleted and recreated empty at version 1. Stamp 4 is
    # what an existing pre-reset install has; 99 is a genuine downgrade.
    import sqlalchemy as sa

    db = tmp_path / "state.db"
    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    with eng.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE legacy (id INTEGER PRIMARY KEY)")
        conn.exec_driver_sql(f"PRAGMA user_version = {stamp}")
    eng.dispose()
    state._engines.clear()

    engine = state.open_db(db)
    insp = sa.inspect(engine)
    names = set(insp.get_table_names())
    assert {"manifest", "repo_guide", "plan", "requirements"} <= names
    assert "legacy" not in names
    with engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA user_version").scalar() == 1
    state._engines.clear()


def test_probe_keeps_unstamped_db_and_never_creates_a_file(tmp_path: Path) -> None:
    # user_version 0 = unstamped (a concurrent first-create in flight): adopt, never delete. The
    # probe logic lives in _dbmigrate.plan_schema, driven by open_db; assert both the plan and that
    # open_db preserves the live file's row rather than wiping it.
    import sqlalchemy as sa

    db = tmp_path / "state.db"
    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    with eng.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE manifest (task_id TEXT PRIMARY KEY, target_repo TEXT, "
            "target_branch TEXT, base_sha TEXT, created TEXT, modified TEXT)"
        )
        conn.exec_driver_sql(
            "INSERT INTO manifest (task_id, target_repo, target_branch, base_sha, created, "
            "modified) VALUES ('task-keep', 'git@h:a/b.git', 'main', '', '2026-01-01', "
            "'2026-01-01')"
        )
        assert conn.exec_driver_sql("PRAGMA user_version").scalar() == 0
    eng.dispose()

    fresh, migrate_from = state._dbmigrate.plan_schema(
        db, schema_version=state.SCHEMA_VERSION, log=state._log, label="state"
    )
    assert fresh is False  # unstamped -> adopt, do not delete
    assert migrate_from is None
    assert db.exists()

    state._engines.clear()
    loaded = state.get_manifest(db, "task-keep")
    assert loaded is not None  # the pre-existing row survived the adopt-and-reconcile
    assert loaded.target_repo == "git@h:a/b.git"
    state._engines.clear()

    missing = tmp_path / "nope.db"
    fresh_missing, _ = state._dbmigrate.plan_schema(
        missing, schema_version=state.SCHEMA_VERSION, log=state._log, label="state"
    )
    assert fresh_missing is True
    assert not missing.exists()


def test_open_db_leaves_a_sibling_plans_directory_alone(tmp_path: Path) -> None:
    # open_db touches only the database files: an unrelated plans/ folder beside a new state.db
    # (and its contents) survives the create.
    plans_dir = tmp_path / "plans"
    plans_dir.mkdir()
    keep = plans_dir / "notes.md"
    keep.write_text("mine\n", encoding="utf-8")
    db = tmp_path / "state.db"
    state._engines.clear()

    state.open_db(db)
    assert db.exists()
    assert plans_dir.is_dir()
    assert keep.read_text(encoding="utf-8") == "mine\n"
    state._engines.clear()


def test_authoritative_write_raises_on_exhausted_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unlike toollog, a state.db write that cannot complete is FATAL to its own tool.
    monkeypatch.setattr(state, "_RETRY_SLEEP_S", 0.0)

    def boom(_path: Path) -> object:
        raise RuntimeError("db down")

    monkeypatch.setattr(state, "open_db", boom)
    with pytest.raises(state.StateError, match="state.db write failed"):
        state.put_manifest(tmp_path / "state.db", state.Manifest(task_id="task-1", target_repo="r"))


# --- requirements --------------------------------------------------------------------------------


def _requirements(**overrides: object) -> Any:
    from centaur.requirements import AcceptanceCriterion, Requirements

    fields: dict[str, object] = {
        "task_id": "task-1",
        "description": "Make the widget spin.",
        "acceptance_criteria": [
            AcceptanceCriterion(name="AC-1", description="it spins"),
            AcceptanceCriterion(name="AC-2", description="it stops"),
        ],
    }
    fields.update(overrides)
    return Requirements(**fields)


def test_put_then_get_requirements_round_trips_ordered_typed_ac(tmp_path: Path) -> None:
    from centaur.requirements import AcceptanceCriterion

    db = tmp_path / "state.db"
    stored = state.put_requirements(db, _requirements())
    assert stored.created and stored.modified  # stamped on write
    loaded = state.get_requirements(db, "task-1")
    assert loaded is not None
    assert loaded.task_id == "task-1"
    assert loaded.description == "Make the widget spin."
    assert [(c.name, c.description) for c in loaded.acceptance_criteria] == [
        ("AC-1", "it spins"),
        ("AC-2", "it stops"),
    ]
    assert all(isinstance(c, AcceptanceCriterion) for c in loaded.acceptance_criteria)


def test_requirements_acceptance_criteria_stored_as_json_list(tmp_path: Path) -> None:
    import json

    from sqlalchemy import text

    db = tmp_path / "state.db"
    state.put_requirements(db, _requirements())
    with state.open_db(db).connect() as conn:
        raw = conn.execute(
            text("SELECT acceptance_criteria FROM requirements WHERE task_id = 'task-1'")
        ).scalar()
    assert json.loads(raw) == [
        {"name": "AC-1", "description": "it spins"},
        {"name": "AC-2", "description": "it stops"},
    ]


def test_put_requirements_upsert_preserves_created(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    first = state.put_requirements(db, _requirements())
    state.put_requirements(db, _requirements(description="changed"))
    after = state.get_requirements(db, "task-1")
    assert after is not None
    assert after.created == first.created
    assert after.description == "changed"


def test_requirements_high_water_survives_a_drop_across_upserts(tmp_path: Path) -> None:
    # The drop-readd path, end to end through the durable store: [a,b] -> [a] ->
    # [a,c]. The stored max_ac carries b's retired number (2), so c is AC-3, never reclaiming AC-2.
    from centaur.requirements import Requirements, assign_names

    db = tmp_path / "state.db"
    r1 = state.put_requirements(
        db, Requirements(task_id="task-1", acceptance_criteria=assign_names(["a", "b"]))
    )
    assert [c.name for c in r1.acceptance_criteria] == ["AC-1", "AC-2"]
    # Drop b (submit just [a]); the stored list loses AC-2 but max_ac must remember it.
    prev = state.get_requirements(db, "task-1")
    assert prev is not None
    r2 = state.put_requirements(
        db,
        Requirements(
            task_id="task-1",
            acceptance_criteria=assign_names(
                ["a"], prev.acceptance_criteria, floor=prev.high_water
            ),
            max_ac=prev.high_water,
        ),
    )
    assert r2.max_ac == 2  # high-water preserved even though AC-2 is gone from the list
    # Re-add a new criterion c: it must be AC-3, not a reused AC-2.
    prev2 = state.get_requirements(db, "task-1")
    assert prev2 is not None
    r3 = state.put_requirements(
        db,
        Requirements(
            task_id="task-1",
            acceptance_criteria=assign_names(
                ["a", "c"], prev2.acceptance_criteria, floor=prev2.high_water
            ),
            max_ac=prev2.high_water,
        ),
    )
    got = [(c.name, c.description) for c in r3.acceptance_criteria]
    assert got == [("AC-1", "a"), ("AC-3", "c")]


def test_get_requirements_is_none_when_absent_or_no_db(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    state.open_db(db)
    assert state.get_requirements(db, "missing-task") is None
    missing = tmp_path / "nope.db"
    assert state.get_requirements(missing, "task-1") is None


def test_requirements_write_is_authoritative_and_raises_on_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(state, "_RETRY_SLEEP_S", 0.0)

    def boom(_path: Path) -> object:
        raise RuntimeError("db down")

    monkeypatch.setattr(state, "open_db", boom)
    with pytest.raises(state.StateError, match="state.db write failed"):
        state.put_requirements(tmp_path / "state.db", _requirements())


def test_abandon_manifest_sets_abandoned_at_and_upserts_never_clear_it(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    state.put_manifest(db, state.Manifest(task_id="task-1", target_repo="git@h:a/b.git"))
    active = state.get_manifest(db, "task-1")
    assert active is not None and active.abandoned_at == "" and not active.abandoned

    # A plain upsert on an active task leaves it active.
    state.put_manifest(db, active.model_copy(update={"base_sha": "abc"}))
    again = state.get_manifest(db, "task-1")
    assert again is not None and again.abandoned_at == ""

    abandoned = state.abandon_manifest(db, "task-1")
    assert abandoned.abandoned and abandoned.abandoned_at
    stamp = abandoned.abandoned_at

    # A later upsert (even one carrying an empty abandoned_at) never clears it.
    state.put_manifest(db, again.model_copy(update={"base_sha": "def"}))
    after = state.get_manifest(db, "task-1")
    assert after is not None and after.abandoned_at == stamp and after.base_sha == "def"


def test_abandon_manifest_write_is_authoritative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "state.db"
    state.put_manifest(db, state.Manifest(task_id="task-1", target_repo="git@h:a/b.git"))

    def boom(_path: Path) -> object:
        raise RuntimeError("db down")

    monkeypatch.setattr(state, "open_db", boom)
    with pytest.raises(state.StateError, match="state.db write failed"):
        state.abandon_manifest(db, "task-1")
