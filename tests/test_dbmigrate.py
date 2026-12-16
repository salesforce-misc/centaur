"""Tests for the shared forward-stepping migration helper (``src/centaur/_dbmigrate.py``).

The helper is the common schema-lifecycle engine for both durable DBs (``toollog.db`` and
``state.db``): it decides fresh-create vs. forward-migrate vs. downgrade-recreate from the on-disk
``PRAGMA user_version`` (:func:`plan_schema`) and runs the registered steps in order, each in its
own transaction, before the additive column reconcile (:func:`apply_schema`). Every test uses a
throwaway ``tmp_path`` DB — never a real state dir.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy import Column, Integer, MetaData, Table, Text

from centaur import _dbmigrate

_log = logging.getLogger("test_dbmigrate")


def _version(db: Path) -> int:
    conn = sqlite3.connect(db)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _make_file(
    db: Path, *, version: int, create: str = "CREATE TABLE t (id INTEGER PRIMARY KEY)"
) -> None:
    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    with eng.begin() as conn:
        conn.exec_driver_sql(create)
        conn.exec_driver_sql(f"PRAGMA user_version = {version}")
    eng.dispose()


# --- plan_schema decision table -------------------------------------------------------------------


def test_plan_schema_absent_file_is_fresh(tmp_path: Path) -> None:
    fresh, migrate_from = _dbmigrate.plan_schema(
        tmp_path / "nope.db", schema_version=2, log=_log, label="t"
    )
    assert fresh is True
    assert migrate_from is None
    # The read-only probe must never create the file it inspects.
    assert not (tmp_path / "nope.db").exists()


def test_plan_schema_current_version_does_nothing(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _make_file(db, version=2)
    fresh, migrate_from = _dbmigrate.plan_schema(db, schema_version=2, log=_log, label="t")
    assert fresh is False
    assert migrate_from is None
    assert db.exists()


def test_plan_schema_unstamped_is_adopted_not_deleted(tmp_path: Path) -> None:
    # user_version 0 = a brand-new file or a concurrent first-create in flight: adopt, never delete.
    db = tmp_path / "t.db"
    _make_file(db, version=0)
    fresh, migrate_from = _dbmigrate.plan_schema(db, schema_version=2, log=_log, label="t")
    assert fresh is False
    assert migrate_from is None
    assert db.exists()  # live file preserved


def test_plan_schema_older_version_migrates_forward(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _make_file(db, version=1)
    fresh, migrate_from = _dbmigrate.plan_schema(db, schema_version=3, log=_log, label="t")
    assert fresh is False
    assert migrate_from == 1  # step forward from the stored version
    assert db.exists()


def test_plan_schema_newer_version_recreates(tmp_path: Path) -> None:
    # A file NEWER than the code (a downgrade) is the one case still delete-and-recreated:
    # migrations only step forward, so a future schema can't be brought down.
    db = tmp_path / "t.db"
    _make_file(db, version=9)
    fresh, migrate_from = _dbmigrate.plan_schema(db, schema_version=2, log=_log, label="t")
    assert fresh is True
    assert migrate_from is None
    assert not db.exists()  # deleted, to be recreated fresh by the engine


def test_plan_schema_non_file_path_is_left_for_the_engine(tmp_path: Path) -> None:
    d = tmp_path / "a_dir"
    d.mkdir()
    fresh, migrate_from = _dbmigrate.plan_schema(d, schema_version=2, log=_log, label="t")
    assert fresh is False
    assert migrate_from is None
    assert d.exists()


# --- apply_schema runs steps in order, each transactional, then the additive reconcile ------------

_meta = MetaData()
_demo = Table(
    "demo",
    _meta,
    Column("id", Integer, primary_key=True),
    Column("a", Text),
    Column("b", Text),  # added purely-additively (no migration) to exercise the reconcile
)


def test_apply_schema_runs_registered_steps_in_order_and_stamps(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    # Start at v1 with only (id, a); the model also declares b (additive) and c is added by a step.
    _make_file(db, version=1, create="CREATE TABLE demo (id INTEGER PRIMARY KEY, a TEXT)")

    order: list[int] = []

    def step_1_to_2(conn: sqlite3.Connection) -> None:
        order.append(1)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(demo)").fetchall()}
        if "c" not in cols:
            conn.execute("ALTER TABLE demo ADD COLUMN c TEXT")

    def step_2_to_3(conn: sqlite3.Connection) -> None:
        order.append(2)
        conn.execute("INSERT INTO demo (a, c) VALUES ('x', 'y')")

    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    _dbmigrate.apply_schema(
        eng,
        schema_version=3,
        metadata=_meta,
        tables=[_demo],
        migrations={1: step_1_to_2, 2: step_2_to_3},
        migrate_from=1,
        log=_log,
        label="t",
    )
    assert order == [1, 2]  # ran in ascending FROM-version order
    assert _version(db) == 3
    with eng.connect() as conn:
        cols = {r[1] for r in conn.exec_driver_sql("PRAGMA table_info(demo)").fetchall()}
    # c came from the migration; b from the additive reconcile (it is in the model but no step).
    assert {"id", "a", "b", "c"} <= cols
    eng.dispose()


def test_apply_schema_failed_step_rolls_back_and_raises(tmp_path: Path) -> None:
    # A step that raises must roll back its own transaction (user_version NOT advanced, its DDL
    # undone) and surface loudly — never silently wipe.
    db = tmp_path / "t.db"
    _make_file(db, version=1, create="CREATE TABLE demo (id INTEGER PRIMARY KEY, a TEXT)")

    def bad_step(conn: sqlite3.Connection) -> None:
        conn.execute("ALTER TABLE demo ADD COLUMN doomed TEXT")
        raise RuntimeError("boom mid-migration")

    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    with pytest.raises(_dbmigrate.DBMigrationError, match="boom mid-migration"):
        _dbmigrate.apply_schema(
            eng,
            schema_version=2,
            metadata=_meta,
            tables=[_demo],
            migrations={1: bad_step},
            migrate_from=1,
            log=_log,
            label="t",
        )
    # The failed step's transaction rolled back entirely: version stayed at 1, its column is gone.
    assert _version(db) == 1
    with eng.connect() as conn:
        cols = {r[1] for r in conn.exec_driver_sql("PRAGMA table_info(demo)").fetchall()}
    assert "doomed" not in cols
    eng.dispose()


def test_apply_schema_missing_step_raises(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _make_file(db, version=1, create="CREATE TABLE demo (id INTEGER PRIMARY KEY, a TEXT)")
    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    with pytest.raises(_dbmigrate.DBMigrationError, match="no migration registered"):
        _dbmigrate.apply_schema(
            eng,
            schema_version=2,
            metadata=_meta,
            tables=[_demo],
            migrations={},  # nothing registered for v1 -> v2
            migrate_from=1,
            log=_log,
            label="t",
        )
    eng.dispose()


def test_apply_schema_fresh_create_without_migrations(tmp_path: Path) -> None:
    db = tmp_path / "t.db"  # does not exist yet
    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    _dbmigrate.apply_schema(
        eng,
        schema_version=2,
        metadata=_meta,
        tables=[_demo],
        migrations={},
        migrate_from=None,  # fresh: nothing to migrate
        log=_log,
        label="t",
    )
    assert _version(db) == 2
    with eng.connect() as conn:
        cols = {r[1] for r in conn.exec_driver_sql("PRAGMA table_info(demo)").fetchall()}
    assert {"id", "a", "b"} <= cols
    eng.dispose()


def test_unlink_db_removes_wal_siblings(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    db.write_text("x")
    (tmp_path / "t.db-wal").write_text("w")
    (tmp_path / "t.db-shm").write_text("s")
    _dbmigrate.unlink_db(db)
    assert not db.exists()
    assert not (tmp_path / "t.db-wal").exists()
    assert not (tmp_path / "t.db-shm").exists()
    # Idempotent: a second call on an already-removed file does not raise.
    _dbmigrate.unlink_db(db)
