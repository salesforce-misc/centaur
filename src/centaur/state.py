"""Durable, canonical work identity: the ``manifest`` / ``repo_guide`` / ``plan`` /
``requirements`` tables.

This is the system spine. One SQLite file, ``<state>/state.db``, separate from the (also durable,
but disposable-telemetry-shaped) ``toollog.db``, holding only *irreducible*, authoritative facts:

* ``manifest`` (PK ``task_id``) — the canonical binding ``task_id -> repo`` plus the two pins
  the event log cannot enforce: ``target_branch`` (the PR base; set at creation) and ``base_sha``
  (the FIXED commit the work session sits on, set once on the first ``open_work_session`` that makes
  a worktree, NEVER advanced). Columns are exactly ``task_id``, ``target_repo``,
  ``target_branch``, ``base_sha``, ``pr_base_repo``, ``abandoned_at``, ``created``, ``modified``
  — nothing derivable. ``abandoned_at`` (empty = active) is the terminal abandon fact, set once by
  :func:`abandon_manifest` and never cleared. ``pr_base_repo`` is the optional override of land's
  fork inference (empty = infer the fork parent via ``gh``; a clone URL = that base repo;
  ``origin`` = stay within ``target_repo``).
  ``repo_key`` (= ``repo_name(target_repo)``) and ``branch`` (= ``task_id``) are DERIVED, so they
  are properties, never columns. There is no ``pushed_sha`` / ``pull_request_url`` /
  ``last_verify`` / ``status`` / ``stage`` column: those are a PROJECTION over the toollog event
  log, or git.
* ``repo_guide`` (PK ``repo_key``) — the per-repo, task-independent build/test guide cache.
* ``plan`` (PK ``task_id``) — the canonical implementation plan (a
  :class:`centaur.plans.StoredPlan` row). One task = one repo = one plan, so ``task_id`` is
  the whole key (``repo_key`` is
  derivable). This is the authoritative home for the plan AND its human approval gate: ``content``
  (the ``PlanContent`` as JSON) and ``status`` (``draft`` | ``approved``) live on ONE row, so an
  approve is a flip on the same row as the content it approves — they physically cannot desync.
  There are NO plan files on disk; :func:`centaur.plans.render_plan` renders a markdown view on
  demand for a tool payload.
* ``requirements`` (PK ``task_id``) — the authoritative description + ordered typed acceptance
  criteria (a :class:`centaur.requirements.Requirements` row; ``acceptance_criteria`` is a JSON list
  of ``{name, description}``). Written only at the creation point (``manifest_create``)
  as a SEPARATE authoritative write after the manifest (no combined transaction — the
  ``@requires(REQUIREMENTS)`` gate catches a half-written pair), and read by plan / implement /
  verify as the single rubric.

Two write contracts distinguish this module from :mod:`centaur.toollog`:

* **state.db writes are AUTHORITATIVE.** The write *is* the operation (``manifest_create`` binds the
  task to a repo; nothing downstream can run without the binding), so a write that exhausts its
  retries raises :class:`StateError` and FAILS its own tool. A tool that READS the manifest and
  finds none also fails — it cannot work without identity.
* **Durable, with forward-stepping schema evolution.** The four tables above, as defined in this
  module, are schema version 1. A purely-additive column is reconciled on open
  (``ALTER TABLE ADD COLUMN``) with no version bump. A change that touches existing rows bumps
  :data:`SCHEMA_VERSION` and registers a ``from_version -> step`` entry in ``_MIGRATIONS`` (see
  :mod:`centaur._dbmigrate`), which migrates an older file in place, preserving its rows. A file
  stamped NEWER than the code (a downgrade) is deleted and recreated, logged loudly.

The store is deliberately low-level (it takes a ``db_path``, never ``Settings``) and PARENT-ONLY:
state.db is never mounted into the sandbox and never added to a child's ``CENTAUR_TURN_*`` inputs.
Current work-state (a projection over toollog + git, plus the manifest's ``abandoned_at``) is
computed one tier up, in :mod:`centaur.tools.manifest`, not here.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
from sqlalchemy import (
    Column,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    event,
    select,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine

from centaur import _dbmigrate, plans
from centaur.agents.implement.types import RepoGuide
from centaur.requirements import AcceptanceCriterion, Requirements

_log = logging.getLogger(__name__)

# Schema version of the concrete-column layout. Version 1 is the ``manifest`` / ``repo_guide`` /
# ``plan`` / ``requirements`` tables as defined below. A purely-additive column needs no bump (the
# additive reconcile adds it); a change that touches existing rows bumps this and registers its
# ``from_version -> step`` entry in ``_MIGRATIONS``. See :mod:`centaur._dbmigrate`.
SCHEMA_VERSION = 1

# SQLite lock wait + the parent-side retry budget on top of it, mirroring toollog. Authoritative
# writes exhaust these before raising, so brief concurrent-writer contention is absorbed, not fatal.
_BUSY_TIMEOUT_MS = 5_000
_WRITE_RETRIES = 3
_RETRY_SLEEP_S = 0.1


class StateError(RuntimeError):
    """A state.db write exhausted its retries (authoritative: fatal to the calling tool)."""


class TaskAbandonedError(ValueError):
    """The task is abandoned (terminal): no tool may mutate or run it again."""

    def __init__(self, task_id: str) -> None:
        super().__init__(f"task {task_id} is abandoned; use a new task id")


class Manifest(BaseModel):
    """One row of the ``manifest`` table: the canonical ``task_id -> repo`` binding plus the pins.

    Only the irreducible facts live here. ``repo_key`` and ``branch`` are DERIVED (properties),
    never stored. ``base_sha`` is the fixed pin, set once and never advanced.

    ``pr_base_repo`` optionally overrides where land opens the PR (land always pushes to
    ``target_repo``). Empty (the default): land infers it — a fork's PR goes to its parent
    (``gh repo view --json isFork,parent``), a non-fork's (or a failed detection's) stays within
    ``target_repo``. A clone URL forces that base repo (fork-of-fork / wrong-parent cases);
    ``"origin"`` (:data:`centaur.workspace.PR_BASE_ORIGIN`) forces the PR to stay on the fork. See
    :func:`centaur.workspace.resolve_pr_target`.
    """

    model_config = ConfigDict(extra="ignore")

    task_id: str
    target_repo: str
    target_branch: str = ""
    base_sha: str = ""
    pr_base_repo: str = ""
    abandoned_at: str = ""
    created: str = ""
    modified: str = ""

    @property
    def abandoned(self) -> bool:
        """Terminal: set once by :func:`abandon_manifest`, never cleared."""
        return bool(self.abandoned_at)

    @property
    def repo_key(self) -> str:
        """``repo_name(target_repo)`` — derived, never stored (lazy import avoids a cycle)."""
        from centaur.workspace import repo_name

        return repo_name(self.target_repo)

    @property
    def branch(self) -> str:
        """The deterministic task branch (= ``task_id``) — derived, never stored."""
        return self.task_id


_metadata = MetaData()

manifest = Table(
    "manifest",
    _metadata,
    Column("task_id", Text, primary_key=True),
    Column("target_repo", Text, nullable=False),
    Column("target_branch", Text, nullable=False, default=""),
    Column("base_sha", Text, nullable=False, default=""),
    # Additive column (reconciled on open, no SCHEMA_VERSION bump): the optional PR-base override.
    Column("pr_base_repo", Text, nullable=False, default=""),
    # Empty = active; an ISO timestamp = abandoned (terminal). Written only by abandon_manifest.
    Column("abandoned_at", Text, nullable=False, default=""),
    Column("created", Text, nullable=False),
    Column("modified", Text, nullable=False),
)

repo_guide = Table(
    "repo_guide",
    _metadata,
    Column("repo_key", Text, primary_key=True),
    Column("guide", Text, nullable=False),  # RepoGuide as JSON
    Column("created", Text, nullable=False),
    Column("modified", Text, nullable=False),
)

plan = Table(
    "plan",
    _metadata,
    Column("task_id", Text, primary_key=True),
    Column("content", Text, nullable=False),  # PlanContent as JSON
    Column("status", Text, nullable=False, default=plans.PLAN_STATUS_DRAFT),
    Column("target_branch", Text, nullable=False, default=""),
    Column("plan_commit", Text, nullable=False, default=""),
    Column("unresolved_review", Text, nullable=False, default="[]"),  # list[PlanReviewFinding] JSON
    Column("author", Text, nullable=False, default="centaur"),
    Column("created", Text, nullable=False),
    Column("modified", Text, nullable=False),
)

requirements = Table(
    "requirements",
    _metadata,
    Column("task_id", Text, primary_key=True),
    Column("description", Text, nullable=False, default=""),
    Column("acceptance_criteria", Text, nullable=False, default="[]"),  # [{name, description}]
    # Monotonic AC-number high-water mark: the largest AC-N ever assigned, so a dropped criterion's
    # number is never reused (see centaur.requirements.Requirements.max_ac).
    Column("max_ac", Integer, nullable=False, default=0),
    Column("created", Text, nullable=False),
    Column("modified", Text, nullable=False),
)

_TABLES = (manifest, repo_guide, plan, requirements)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# --- engine + schema lifecycle --------------------------------------------------------------------

_engines: dict[str, Engine] = {}
_engines_lock = threading.Lock()


# Forward-stepping migrations keyed by FROM version (``N`` migrates ``vN -> v(N+1)``); see
# :mod:`centaur._dbmigrate`. To add the first step, bump :data:`SCHEMA_VERSION` to 2 and register
# ``1: _migrate_1_to_2``.
_MIGRATIONS: _dbmigrate.MigrationRegistry = {}


def _make_engine(path: Path) -> Engine:
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{path}",
        future=True,
        connect_args={"check_same_thread": False, "timeout": _BUSY_TIMEOUT_MS / 1000},
    )

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_conn: Any, _record: Any) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.close()

    return engine


def _reconcile_schema(engine: Engine, *, migrate_from: int | None) -> None:
    """Create tables, run forward migrations to the target, add missing columns, stamp version.

    Delegates to :func:`centaur._dbmigrate.apply_schema`. ``migrate_from`` (from
    :func:`centaur._dbmigrate.plan_schema`) is the on-disk version to step forward from, or ``None``
    when there is nothing to migrate (fresh/current/unstamped).
    """
    _dbmigrate.apply_schema(
        engine,
        schema_version=SCHEMA_VERSION,
        metadata=_metadata,
        tables=_TABLES,
        migrations=_MIGRATIONS,
        migrate_from=migrate_from,
        log=_log,
        label="state",
    )


def open_db(path: Path) -> Engine:
    """Return a ready-to-use engine for ``state.db``, creating/reconciling the schema once.

    Safe to call concurrently and repeatedly: the engine is cached per path, WAL allows a writer
    alongside readers, and the reconcile is idempotent. A file stamped below ``SCHEMA_VERSION`` is
    MIGRATED forward in place (identity preserved); only a file stamped NEWER than the code (a
    downgrade) is deleted and recreated.
    """
    key = str(path)
    with _engines_lock:
        engine = _engines.get(key)
        if engine is None:
            _fresh, migrate_from = _dbmigrate.plan_schema(
                path, schema_version=SCHEMA_VERSION, log=_log, label="state"
            )
            engine = _make_engine(path)
            _reconcile_schema(engine, migrate_from=migrate_from)
            _engines[key] = engine
    return engine


# --- writes (authoritative: retried, fatal on exhaustion) -----------------------------------------


def _write(db_path: Path, label: str, stmts: Sequence[tuple[Any, Any]]) -> None:
    """Run ``(stmt, params)`` pairs in one transaction with a bounded retry; raise on exhaustion."""
    last_exc: Exception | None = None
    for attempt in range(_WRITE_RETRIES):
        try:
            engine = open_db(db_path)
            with engine.begin() as conn:
                for stmt, params in stmts:
                    if params is None:
                        conn.execute(stmt)
                    else:
                        conn.execute(stmt, params)
            return
        except Exception as exc:  # noqa: BLE001 - retried; re-raised as StateError on exhaustion
            last_exc = exc
            if attempt < _WRITE_RETRIES - 1:
                time.sleep(_RETRY_SLEEP_S)
                continue
    raise StateError(f"state.db write failed ({label}): {last_exc}") from last_exc


def put_manifest(db_path: Path, row: Manifest) -> Manifest:
    """Upsert the manifest row (authoritative). Stamps ``modified``; sets ``created`` once.

    An existing row keeps its original ``created`` (never overwritten); every other column is set to
    the given values, so a caller does a read-modify-write to preserve ``base_sha`` (never re-pinned
    by this store — the caller decides). Returns the stored row (with timestamps filled).

    **The ``task_id -> repo`` binding is immutable.** A task targets exactly one repo,
    resolved once at creation. Re-binding an existing task to a DIFFERENT repo would strand its
    pinned ``base_sha`` and approved plan against a repo they do not belong to (a later
    implement/verify would attach to the new repo with the old plan and an invalid diff base), so a
    conflicting bind is rejected here — the single chokepoint every creation seam (manifest_create,
    session reuse) writes through. (A plan draft is not a creation point: it requires an
    existing manifest.) Equivalence is by ``repo_key``
    (``repo_name``-normalized), so differing URL spellings of the SAME repo are fine.

    **``pr_base_repo`` is keep-if-empty, overwrite-if-set.** An empty value keeps the stored one,
    so a writer that does not set it (:func:`centaur.workspace.open_work_session`)
    never wipes it and the returned row carries it; a non-empty value overwrites it. Unlike
    ``target_repo`` there is no rebind guard: the override pins no state it could strand, so a
    correction before land is safe.
    """
    existing = get_manifest(db_path, row.task_id)
    if (
        existing is not None
        and existing.target_repo
        and row.target_repo
        and existing.repo_key != row.repo_key
    ):
        raise StateError(
            f"task {row.task_id} is already bound to {existing.target_repo!r} "
            f"({existing.repo_key}); refusing to rebind it to {row.target_repo!r} "
            f"({row.repo_key}). A task targets exactly one repo; use a new task id "
            "for the other repo."
        )
    if existing is not None and not row.pr_base_repo:
        row = row.model_copy(update={"pr_base_repo": existing.pr_base_repo})
    now = _now()
    if not row.created:
        row = row.model_copy(update={"created": now})
    row = row.model_copy(update={"modified": now})
    values = {
        "task_id": row.task_id,
        "target_repo": row.target_repo,
        "target_branch": row.target_branch,
        "base_sha": row.base_sha,
        "pr_base_repo": row.pr_base_repo,
        "created": row.created,
        "modified": row.modified,
    }
    stmt = (
        sqlite_insert(manifest)
        .values(**values)
        .on_conflict_do_update(
            index_elements=["task_id"],
            set_={
                "target_repo": values["target_repo"],
                "target_branch": values["target_branch"],
                "base_sha": values["base_sha"],
                "pr_base_repo": values["pr_base_repo"],
                "modified": values["modified"],
            },
        )
    )
    _write(db_path, f"manifest {row.task_id}", [(stmt, None)])
    return row.model_copy(update={"abandoned_at": existing.abandoned_at if existing else ""})


def abandon_manifest(db_path: Path, task_id: str) -> Manifest:
    """Mark the task abandoned (authoritative, terminal). Returns the re-read row.

    Idempotent at the SQL level: the ``abandoned_at = ''`` guard means a second (or concurrent)
    abandon never overwrites the first timestamp. :func:`put_manifest` never writes the column, so
    no upsert can clear it.
    """
    now = _now()
    stmt = (
        manifest.update()
        .where(manifest.c.task_id == task_id, manifest.c.abandoned_at == "")
        .values(abandoned_at=now, modified=now)
    )
    _write(db_path, f"abandon {task_id}", [(stmt, None)])
    row = get_manifest(db_path, task_id)
    if row is None:
        raise StateError(f"no manifest for task {task_id}; nothing to abandon")
    return row


def put_repo_guide(db_path: Path, repo_key: str, guide: RepoGuide) -> None:
    """Upsert the per-repo guide cache (authoritative), keyed by ``repo_key``."""
    now = _now()
    payload = json.dumps(guide.model_dump())
    stmt = (
        sqlite_insert(repo_guide)
        .values(repo_key=repo_key, guide=payload, created=now, modified=now)
        .on_conflict_do_update(
            index_elements=["repo_key"], set_={"guide": payload, "modified": now}
        )
    )
    _write(db_path, f"repo_guide {repo_key}", [(stmt, None)])


def put_plan(db_path: Path, stored: plans.StoredPlan) -> plans.StoredPlan:
    """Upsert the plan row (authoritative). Stamps ``modified``; sets ``created`` once.

    The canonical plan AND its human approval gate on ONE atomic row: ``content`` (the
    ``PlanContent`` JSON) and ``status`` are written together, so an approve can never desync from
    the content it approves. Like :func:`put_manifest`, an existing row keeps its original
    ``created`` (never overwritten) and every other column is replaced, so a caller does a
    read-modify-write to carry forward anything it must preserve. Returns the stored plan (with
    timestamps filled).
    """
    now = _now()
    if not stored.created:
        stored = stored.model_copy(update={"created": now})
    stored = stored.model_copy(update={"modified": now})
    content = stored.content.model_dump_json()
    unresolved = json.dumps([f.model_dump() for f in stored.unresolved_review])
    values = {
        "task_id": stored.task_id,
        "content": content,
        "status": stored.status,
        "target_branch": stored.target_branch,
        "plan_commit": stored.plan_commit,
        "unresolved_review": unresolved,
        "author": stored.author,
        "created": stored.created,
        "modified": stored.modified,
    }
    stmt = (
        sqlite_insert(plan)
        .values(**values)
        .on_conflict_do_update(
            index_elements=["task_id"],
            set_={
                "content": values["content"],
                "status": values["status"],
                "target_branch": values["target_branch"],
                "plan_commit": values["plan_commit"],
                "unresolved_review": values["unresolved_review"],
                "author": values["author"],
                "modified": values["modified"],
            },
        )
    )
    _write(db_path, f"plan {stored.task_id}", [(stmt, None)])
    return stored


def put_requirements(db_path: Path, row: Requirements) -> Requirements:
    """Upsert the requirements row (authoritative). Stamps ``modified``; keeps ``created``.

    A SEPARATE write from :func:`put_manifest` (the manifest is written first); a failure here
    leaves a manifest without requirements, which the ``@requires(REQUIREMENTS)`` gate refuses.
    Returns the stored row (with timestamps filled).
    """
    now = _now()
    if not row.created:
        existing = get_requirements(db_path, row.task_id)
        row = row.model_copy(update={"created": existing.created if existing else now})
    row = row.model_copy(update={"modified": now})
    criteria = json.dumps([c.model_dump() for c in row.acceptance_criteria])
    # The high-water mark is monotonic: never below the live max or the incoming max_ac, so a
    # dropped AC-N is never reclaimed by a later write.
    max_ac = row.high_water
    values = {
        "task_id": row.task_id,
        "description": row.description,
        "acceptance_criteria": criteria,
        "max_ac": max_ac,
        "created": row.created,
        "modified": row.modified,
    }
    stmt = (
        sqlite_insert(requirements)
        .values(**values)
        .on_conflict_do_update(
            index_elements=["task_id"],
            set_={
                "description": values["description"],
                "acceptance_criteria": values["acceptance_criteria"],
                "max_ac": values["max_ac"],
                "modified": values["modified"],
            },
        )
    )
    row = row.model_copy(update={"max_ac": max_ac})
    _write(db_path, f"requirements {row.task_id}", [(stmt, None)])
    return row


# --- reads (fatal-absent semantics are the caller's; here a miss is None) -------------------------


def _row_to_manifest(row: Any) -> Manifest:
    return Manifest(
        task_id=row["task_id"],
        target_repo=row["target_repo"],
        target_branch=row["target_branch"] or "",
        base_sha=row["base_sha"] or "",
        pr_base_repo=row["pr_base_repo"] or "",
        abandoned_at=row["abandoned_at"] or "",
        created=row["created"] or "",
        modified=row["modified"] or "",
    )


def get_manifest(db_path: Path, task_id: str) -> Manifest | None:
    """The manifest row for ``task_id``, or ``None`` when absent (the caller decides fatality)."""
    if not db_path.exists():
        return None
    engine = open_db(db_path)
    with engine.connect() as conn:
        row = conn.execute(select(manifest).where(manifest.c.task_id == task_id)).mappings().first()
    return _row_to_manifest(row) if row is not None else None


def list_manifests(db_path: Path) -> list[Manifest]:
    """Every manifest row, newest ``created`` first; ``[]`` if there is no DB."""
    if not db_path.exists():
        return []
    engine = open_db(db_path)
    with engine.connect() as conn:
        rows = conn.execute(
            select(manifest).order_by(manifest.c.created.desc(), manifest.c.task_id.asc())
        ).mappings()
        return [_row_to_manifest(row) for row in rows]


def get_repo_guide(db_path: Path, repo_key: str) -> RepoGuide | None:
    """The cached :class:`RepoGuide` for ``repo_key``, or ``None`` (missing / unreadable / invalid).

    Disposable-read semantics: a shape surprise returns ``None`` so a caller falls back to a fresh
    discovery rather than failing. (The WRITE is authoritative; the READ is best-effort.)
    """
    if not db_path.exists():
        return None
    try:
        engine = open_db(db_path)
        with engine.connect() as conn:
            row = (
                conn.execute(select(repo_guide.c.guide).where(repo_guide.c.repo_key == repo_key))
                .mappings()
                .first()
            )
        if row is None:
            return None
        return RepoGuide.model_validate(json.loads(row["guide"]))
    except Exception as exc:  # noqa: BLE001 - a cache read never fails the caller
        _log.warning("state: could not read repo_guide %s: %s", repo_key, exc)
        return None


def get_plan(db_path: Path, task_id: str) -> plans.StoredPlan | None:
    """The canonical :class:`~centaur.plans.StoredPlan` for ``task_id``, or ``None`` when absent.

    Reassembles the typed plan from the ``plan`` row's columns (``content`` is the ``PlanContent``
    JSON, ``unresolved_review`` the findings JSON). A missing DB / row is ``None`` (the caller
    decides fatality — the approval gate treats a missing plan as "not approved"); a malformed row
    also returns ``None`` so a best-effort reader falls back rather than crashing.
    """
    if not db_path.exists():
        return None
    try:
        engine = open_db(db_path)
        with engine.connect() as conn:
            row = conn.execute(select(plan).where(plan.c.task_id == task_id)).mappings().first()
        if row is None:
            return None
        return plans.StoredPlan(
            task_id=row["task_id"],
            target_branch=row["target_branch"] or "",
            status=row["status"] or plans.PLAN_STATUS_DRAFT,
            author=row["author"] or "centaur",
            created=row["created"] or "",
            modified=row["modified"] or "",
            plan_commit=row["plan_commit"] or "",
            content=plans.PlanContent.model_validate_json(row["content"]),
            unresolved_review=[
                plans.PlanReviewFinding.model_validate(f)
                for f in json.loads(row["unresolved_review"] or "[]")
            ],
        )
    except Exception as exc:  # noqa: BLE001 - a malformed row never crashes a reader
        _log.warning("state: could not read plan %s: %s", task_id, exc)
        return None


def get_requirements(db_path: Path, task_id: str) -> Requirements | None:
    """The :class:`~centaur.requirements.Requirements` for ``task_id``, or ``None`` when absent.

    A missing DB / row is ``None`` (the caller decides fatality — ``@requires(REQUIREMENTS)``
    refuses); a malformed row is logged and also returns ``None``, the same contract as
    :func:`get_plan`.
    """
    if not db_path.exists():
        return None
    try:
        engine = open_db(db_path)
        with engine.connect() as conn:
            row = (
                conn.execute(select(requirements).where(requirements.c.task_id == task_id))
                .mappings()
                .first()
            )
        if row is None:
            return None
        return Requirements(
            task_id=row["task_id"],
            description=row["description"] or "",
            acceptance_criteria=[
                AcceptanceCriterion.model_validate(c)
                for c in json.loads(row["acceptance_criteria"] or "[]")
            ],
            max_ac=row["max_ac"] or 0,
            created=row["created"] or "",
            modified=row["modified"] or "",
        )
    except Exception as exc:  # noqa: BLE001 - a malformed row never crashes a reader
        _log.warning("state: could not read requirements %s: %s", task_id, exc)
        return None
