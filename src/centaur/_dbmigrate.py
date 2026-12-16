"""Forward-stepping schema migrations for centaur's durable SQLite DBs.

Shared by :mod:`centaur.toollog` and :mod:`centaur.state`, which have the same schema-lifecycle
shape: a ``PRAGMA user_version`` stamp plus an additive-column reconcile. Migrations are
NON-DESTRUCTIVE and forward-stepping, so a schema bump preserves the durable rows instead of wiping
them.

Given the on-disk ``user_version`` V and a module's target ``schema_version``:

* **V == target** — current. Only the additive reconcile runs (the graceful path for a purely
  additive column added to the model without a version bump).
* **V == 0** — unstamped: a brand-new file, OR another process's first-time create still in flight
  (the stamp is written last). Treated as adopt-and-reconcile, never fresh-create and never deleted,
  so a concurrent first create is never torn out from under the other process. The read-only probe
  itself never creates the file it inspects, so it can't manufacture a phantom stale file.
* **0 < V < target** — run each registered migration step for ``V, V+1, …, target-1`` IN ORDER,
  each in its own transaction, bumping ``user_version`` to the next version only after the step
  commits. A step that raises rolls its transaction back (so ``user_version`` does NOT advance past
  the failed step) and propagates: a failed migration surfaces LOUDLY and never falls back to wiping
  data.
* **V > target** — the file is NEWER than the running code (a code downgrade). Migrations can only
  step forward, so this one case deletes and recreates the file, logged loudly: there is no way to
  migrate a future schema down to the one this code understands.

A migration step is a ``Callable[[sqlite3.Connection], None]`` registered by its FROM version (key
``N`` migrates ``vN -> v(N+1)``). It receives the raw DBAPI connection inside an already-open
transaction and MUST be idempotent — guard every ``ALTER``/``CREATE`` with an existence check — so a
re-apply (after a partial prior run, or against a file that already carries the change) is a no-op.
Steps run on the raw connection, not via SQLAlchemy's ``engine.begin()``, because pysqlite executes
DDL in autocommit under ``engine.begin()`` (the DDL would NOT roll back on error); an explicit
``BEGIN`` on the raw connection gives true all-or-nothing DDL + version stamp.

To add a migration: bump the module's ``SCHEMA_VERSION`` and register the ``from_version -> step``
entry in its ``_MIGRATIONS`` dict. Purely additive column changes still need no migration at all —
the additive reconcile adds them — but a change that must touch existing rows (backfill, rename,
re-type) is a migration.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from sqlalchemy import MetaData, Table, inspect
from sqlalchemy.engine import Engine

# A single forward step. It receives the raw DBAPI connection inside an open transaction and must be
# idempotent (every change guarded by an existence check).
Migration = Callable[[sqlite3.Connection], None]
MigrationRegistry = Mapping[int, Migration]

# ``PRAGMA user_version`` of a file that has not been stamped yet: a brand-new file, or one whose
# first-time create has not committed its stamp.
_UNSTAMPED = 0


class DBMigrationError(RuntimeError):
    """A schema migration step failed (or none was registered for a needed version)."""


def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def unlink_db(path: Path) -> None:
    """Remove the SQLite file and its WAL/SHM siblings. Never raises on a missing file."""
    for target in (path, _sibling(path, "-wal"), _sibling(path, "-shm")):
        target.unlink(missing_ok=True)


def plan_schema(
    path: Path, *, schema_version: int, log: logging.Logger, label: str
) -> tuple[bool, int | None]:
    """Decide how to bring ``path`` to ``schema_version``; return ``(fresh, migrate_from)``.

    ``fresh`` is whether the DB will be created from scratch (an absent file, or one deleted here
    because it is newer than the code). ``migrate_from`` is the on-disk version to step forward from
    when ``0 < V < schema_version``, else ``None``. See the module docstring for the full decision
    table. The probe opens the file READ-ONLY so it never creates the file it inspects; a probe
    failure returns ``(False, None)`` (defer to the engine to report) rather than blocking open.
    """
    if not path.exists():
        return True, None  # absent -> created fresh by the engine
    if not path.is_file():
        return False, None  # not a regular file: let the engine surface the error
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - a probe failure never blocks opening the DB
        log.warning("%s: could not probe %s: %s", label, path, exc)
        return False, None
    if version == schema_version:
        return False, None  # current: only the additive reconcile runs
    if version == _UNSTAMPED:
        # Unstamped: a brand-new file, or a concurrent first-time create whose stamp has not
        # committed. Adopt it (the reconcile is idempotent); NEVER delete a possibly-live file.
        return False, None
    if version < schema_version:
        return False, version  # forward-migrate from the stored version
    # version > schema_version: the file is newer than the code. Migrations only step forward, so
    # this is the one case we still delete-and-recreate (can't migrate a future schema down).
    log.warning(
        "%s: on-disk schema v%s is newer than code v%s; recreating %s (downgrade not migratable)",
        label,
        version,
        schema_version,
        path,
    )
    unlink_db(path)
    return True, None


def _run_migrations(
    engine: Engine,
    migrations: MigrationRegistry,
    *,
    from_version: int,
    target: int,
    log: logging.Logger,
    label: str,
) -> None:
    """Run the registered steps ``from_version -> … -> target``, each in its own transaction.

    Each step runs on the raw DBAPI connection inside an explicit ``BEGIN``; its ``user_version``
    bump commits atomically with it. A step that raises rolls its own transaction back (so the stamp
    does not advance) and re-raises as :class:`DBMigrationError`, so open fails loudly and the file
    is left intact at the last good version — never wiped.
    """
    for version in range(from_version, target):
        step = migrations.get(version)
        if step is None:
            raise DBMigrationError(
                f"{label}: no migration registered for v{version} -> v{version + 1}"
            )
        log.info("%s: migrating schema v%s -> v%s", label, version, version + 1)
        raw = engine.raw_connection()
        try:
            dbapi: sqlite3.Connection = raw.driver_connection  # type: ignore[assignment]
            try:
                # Explicit BEGIN IMMEDIATE on the raw connection so the DDL in the step AND the
                # version bump are one all-or-nothing transaction (pysqlite would otherwise run DDL
                # in autocommit under engine.begin(), defeating the rollback-on-error guarantee).
                dbapi.execute("BEGIN IMMEDIATE")
                step(dbapi)
                dbapi.execute(f"PRAGMA user_version = {version + 1}")
                dbapi.commit()
            except BaseException as exc:
                dbapi.rollback()
                raise DBMigrationError(
                    f"{label}: migration v{version} -> v{version + 1} failed: {exc}"
                ) from exc
        finally:
            raw.close()


def apply_schema(
    engine: Engine,
    *,
    schema_version: int,
    metadata: MetaData,
    tables: Sequence[Table],
    migrations: MigrationRegistry,
    migrate_from: int | None,
    log: logging.Logger,
    label: str,
) -> None:
    """Create missing tables, run forward migrations, add missing columns, stamp ``user_version``.

    Idempotent and safe to call on every open. Order matters: ``create_all`` first (a no-op on an
    existing file), then the forward migrations (when ``migrate_from`` is set) to the target
    version, then the additive ``ALTER TABLE ADD COLUMN`` reconcile as a safety net for
    purely-additive model columns that need no version bump, then the version stamp. Migrations run
    FIRST so a migration that adds a column the model also declares is not double-applied (the
    additive pass then finds it present and skips it).
    """
    metadata.create_all(engine, checkfirst=True)
    if migrate_from is not None:
        _run_migrations(
            engine,
            migrations,
            from_version=migrate_from,
            target=schema_version,
            log=log,
            label=label,
        )
    with engine.begin() as conn:
        insp = inspect(conn)
        for table in tables:
            existing = {col["name"] for col in insp.get_columns(table.name)}
            for col in (c for c in table.columns if c.name not in existing):
                coltype = col.type.compile(dialect=engine.dialect)
                conn.exec_driver_sql(f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {coltype}')
                log.info("%s: added column %s to %s", label, col.name, table.name)
        conn.exec_driver_sql(f"PRAGMA user_version = {schema_version}")
