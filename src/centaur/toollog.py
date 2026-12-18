"""Local tool-call observability: the ``toollog`` / ``turnlog`` / ``messagelog`` SQLite tables.

Every MCP tool call centaur serves — a plan draft/revise/approve, an implement, a verify, a land, a
preflight, a reflect, a manifest create/get/list/abandon — and every agent turn it runs
produces signal we otherwise discard. This module persists it in ``<state>/toollog.db`` as three
tables joined by UUID, so "what did this call do, what did its turns cost, what did the model say"
is queryable locally without Phoenix running:

* ``toollog`` — one row per MCP tool call (``tool_uuid``, ``tool``, ``status``, ``created_at``,
  ``duration_ms``, the indexed ``manifest_id`` == the task id), the tool's typed returned payload
  in ``result`` and the call's context (repo, mode, …) in ``attributes``. The :func:`tool_call`
  scope writes a ``pending`` row at ENTRY and updates it to ``ok``/``error`` at exit, so a hard
  crash (SIGKILL/OOM/power) leaves a dangling ``pending`` row — the recoverable "this tool was
  running when we died" signal the work-state projection reads.

This DB is **DURABLE**, not disposable: it is the event history the work-state projection (see
:mod:`centaur.manifest`) computes current state from. Writes are retried but remain NON-FATAL to the
host tool — a lost write degrades only the projection's narrative, never the user's real work (which
is in git). A schema change that touches existing rows is migrated forward in place (see Schema
below), so it preserves the projection's history rather than wiping it.
* ``turnlog`` — one row per agent turn inside a call, carrying the call's ``tool_uuid`` (the join
  supplies ``tool``). The universal model metrics are concrete columns: ``model``, ``requests``,
  ``tool_calls``, ``total_tokens`` and the five token counts (``input``/``output``/``cache_read``/
  ``cache_write``/``reasoning``). The resolved sandbox facts live in the ``sandbox`` JSON column;
  everything else agent-specific (stage, agent, mode, diagnostics, warnings, …) in ``attributes``.
* ``messagelog`` — one row per pydantic-ai message of a turn (``turn_uuid``, ``message_index``),
  with the bulky ``parts`` plus per-message kind/model/timestamp/finish reason/token counts.

``attributes`` / ``result`` / ``sandbox`` / ``parts`` are JSON blobs: SQLite's JSON1 functions query
them (``json_extract(attributes, '$.task_id')``), so adding a field to one tool needs no schema
change. Every call and turn stamps ``centaur_version`` into its ``attributes``.

Design points:

* **One scope per tool call.** :func:`tool_call` generates the ``tool_uuid`` and publishes it in a
  ``ContextVar`` (it propagates into ``asyncio.to_thread`` and child tasks), so
  :func:`new_turn_record` picks it up without threading it through every ``*Deps``. A turn recorded
  outside any scope gets a fresh orphan ``tool_uuid`` and is still recorded.
* **Parallelizable by construction.** SQLite in WAL mode with a ``busy_timeout`` (plus a small
  retry) lets concurrent writers insert without any flock or shared lock.
* **Retried, non-fatal to the host tool.** The record functions retry transient failures (lock
  contention, IO), then swallow and log what they cannot write: a lost event-log write must never
  fail the user's real work. Callers still wrap them defensively. (This is the opposite contract to
  :mod:`centaur.state`, whose authoritative writes are fatal to their own tool on exhaustion.)
* **Captured at the source.** Model metrics and messages come from the pydantic-ai run object in the
  child (see ``agents/*/child.py``); the sandbox view from nono's per-exec
  ``session_diagnostics()``; the parent assembles the :class:`TurnRecord`.

Retention: only ``messagelog`` is retention-limited (``[toollog] message_retention_days``; 0 keeps
no messages and :func:`record_turn` then writes none). :func:`_sweep_messages` runs when the engine
is created and at most once a day per process afterwards (the MCP server is long-lived), then runs
``PRAGMA incremental_vacuum``. The DB is created with ``auto_vacuum=INCREMENTAL`` so the swept pages
are actually returned to the filesystem without a full, locking ``VACUUM``; auto_vacuum can only be
chosen before tables exist, so it is set at creation and is a no-op on an existing (already
incremental) file that a migration reuses.

Schema: the file carries a ``PRAGMA user_version``; :data:`SCHEMA_VERSION` 1 is the three tables as
defined in this module (including the indexed ``toollog.manifest_id``). Lifecycle is shared with
:mod:`centaur.state` via :mod:`centaur._dbmigrate`. A purely-additive model column is reconciled on
open (``ALTER TABLE ADD COLUMN``) with no version bump. A change that touches existing rows bumps
:data:`SCHEMA_VERSION` and registers a step in :data:`_MIGRATIONS` (keyed by FROM version; ``N``
migrates ``vN -> v(N+1)``), run in its own transaction, preserving rows. An unstamped file
(``user_version == 0``) is adopted as "a create possibly in progress", not stale, so a process
opening the DB concurrently with another's first-time create never deletes the live file underneath
it. A file stamped NEWER than the code (a downgrade) is deleted and recreated, logged loudly.

Privacy: ``messagelog.parts`` holds FULL model messages (raw prompts/outputs), so message storage
is off by default: at ``[toollog] message_retention_days = 0`` no messagelog rows are written and
any existing ones are swept. An operator opts in by setting it above 0 (for debugging, or for the
``centaur_reflect`` judge). The DB is local-only state under the XDG state dir.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    event,
    insert,
    select,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine
from sqlalchemy.types import TypeDecorator

from centaur import _dbmigrate

_log = logging.getLogger(__name__)

# Schema version of the concrete-column layout. Version 1 is the ``toollog`` (with the indexed,
# nullable ``manifest_id``), ``turnlog`` and ``messagelog`` tables as defined below. Purely additive
# columns are reconciled on open without a bump, and tool/agent-specific fields live in the JSON
# blobs and never need one. A change that touches existing rows (a backfill / rename / re-type)
# bumps this and registers its ``from_version -> step`` entry in ``_MIGRATIONS`` below.
SCHEMA_VERSION = 1

# Days of messagelog history kept by default (mirrors ``config.ToollogConfig``).
DEFAULT_MESSAGE_RETENTION_DAYS = 0

# How often a long-lived process re-sweeps messagelog after the sweep at engine creation.
_SWEEP_INTERVAL_S = 24 * 3600.0

# How long SQLite waits on a locked DB before erroring, and the parent-side retry budget on top of
# it. Together these absorb the brief contention of concurrent writers committing at once.
_BUSY_TIMEOUT_MS = 5_000
_WRITE_RETRIES = 3
_RETRY_SLEEP_S = 0.1


def _resolve_version() -> str:
    """The installed ``centaur`` version, or ``"unknown"`` (never raises)."""
    try:
        return importlib.metadata.version("centaur-factory")
    except Exception:  # noqa: BLE001 - version lookup must never fail a turn
        return "unknown"


# The factory build that wrote a row, stamped into every call's and turn's ``attributes``.
# A string (not None) because None-valued attributes are dropped.
CENTAUR_VERSION = _resolve_version()


class _Json(TypeDecorator[Any]):
    """A TEXT column holding JSON. Serializes on write, parses on read; ``None`` stays ``None``.

    Tolerant on write: an unserializable value becomes ``None`` rather than failing the record.
    """

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> str | None:
        if value is None:
            return None
        try:
            return json.dumps(value, default=str)
        except (TypeError, ValueError):
            return None

    def process_result_value(self, value: Any, dialect: Any) -> Any:
        if value is None:
            return None
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value


_metadata = MetaData()

# The schema. Concrete columns are universal and indexable; the JSON blobs carry everything
# tool/agent-specific. Keep concrete columns additive (see module docstring).
toollog = Table(
    "toollog",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tool_uuid", Text, nullable=False, unique=True),
    Column("tool", Text, nullable=False),
    # The task this call is for, promoted from ``attributes`` to a concrete, INDEXED column
    # because the work-state projection does ``WHERE manifest_id = ?`` on the hot path. NULLABLE
    # because some tools have no task (preflight).
    Column("manifest_id", Text),
    Column("status", Text, nullable=False),
    Column("created_at", Text, nullable=False),
    Column("duration_ms", Integer),
    # The tool's returned payload.
    Column("result", _Json),
    Column("attributes", _Json),
    Index("ix_toollog_tool_created_at", "tool", "created_at"),
    Index("ix_toollog_manifest_id", "manifest_id"),
)

_TOKEN_COLUMNS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
)

turnlog = Table(
    "turnlog",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("turn_uuid", Text, nullable=False, unique=True),
    Column("tool_uuid", Text, nullable=False, index=True),
    Column("created_at", Text, nullable=False),
    Column("duration_ms", Integer),
    Column("status", Text, nullable=False),
    Column("model", Text),
    *(Column(name, Integer) for name in _TOKEN_COLUMNS),
    Column("requests", Integer),
    Column("tool_calls", Integer),
    Column("total_tokens", Integer),
    Column("sandbox", _Json),
    Column("attributes", _Json),
)

messagelog = Table(
    "messagelog",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("turn_uuid", Text, nullable=False, index=True),
    Column("message_index", Integer, nullable=False),
    # When the row was written (the turn's created_at); the retention sweep's key.
    Column("created_at", Text, nullable=False, index=True),
    Column("kind", Text),
    Column("model_id", Text),
    Column("timestamp", Text),
    Column("finish_reason", Text),
    *(Column(name, Integer) for name in _TOKEN_COLUMNS),
    Column("parts", _Json),
    UniqueConstraint("turn_uuid", "message_index", name="uq_messagelog_turn_index"),
)

_TABLES = (toollog, turnlog, messagelog)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _drop_empty(values: Mapping[str, Any]) -> dict[str, Any]:
    """Drop None / False / empty values so the JSON blobs stay lean."""
    return {
        k: v
        for k, v in values.items()
        if v is not None and v is not False and not (isinstance(v, list | dict | str) and not v)
    }


# --- tool-call scope ------------------------------------------------------------------------------


# The status of a row written at tool ENTRY, before the body runs. A hard crash leaves it, which is
# the recoverable "this tool was running when we died" signal the projection reads.
STATUS_PENDING = "pending"


@dataclass
class ToolCall:
    """One MCP tool call in flight: its identity, outcome and the ``toollog`` row it becomes.

    The tool sets ``result`` (its returned payload) and, where meaningful, ``status``; workflows add
    call-level context to ``attributes`` via :func:`current_tool_call`. ``manifest_id`` is the task
    this call is for (``None`` for preflight); it becomes the indexed column
    the work-state projection filters on.
    """

    tool_uuid: str
    tool: str
    created_at: str
    timer: TurnTimer
    manifest_id: str | None = None
    status: str | None = None
    result: Any = None
    attributes: dict[str, Any] = field(default_factory=dict)


_current_call: ContextVar[ToolCall | None] = ContextVar("centaur_tool_call", default=None)


def current_tool_call() -> ToolCall | None:
    """The :class:`ToolCall` of the enclosing :func:`tool_call` scope, or ``None``."""
    return _current_call.get()


@asynccontextmanager
async def tool_call(
    db_path: Path,
    tool: str,
    *,
    manifest_id: str | None = None,
    attributes: Mapping[str, Any] | None = None,
    retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS,
) -> AsyncIterator[ToolCall]:
    """Scope one MCP tool call: write a ``pending`` row at entry, update it to ``ok``/``error``.

    A ``pending`` row is written when the scope opens (publishing the ``tool_uuid``), then updated
    on exit: the explicitly set ``status`` else ``ok``, or ``error`` with
    ``attributes.error = "<Type>: <msg>"`` on an escaping exception (re-raised). A hard crash leaves
    the ``pending`` row dangling — the recoverable "this tool was running when we died" signal.
    ``manifest_id`` is the task id (``None`` for preflight). Both the entry
    insert and the exit update are best-effort: a recording failure never fails the tool.
    """
    call = ToolCall(
        tool_uuid=uuid.uuid4().hex,
        tool=tool,
        created_at=_now(),
        timer=TurnTimer(),
        manifest_id=manifest_id,
        attributes={"centaur_version": CENTAUR_VERSION, **(attributes or {})},
    )
    token = _current_call.set(call)
    # Best-effort pending row at ENTRY (off the loop like the exit write), so an interrupted tool
    # leaves a dangling ``pending`` row instead of no row at all.
    try:
        await asyncio.to_thread(record_pending, db_path, call, retention_days=retention_days)
    except Exception as exc:  # noqa: BLE001 - telemetry must never raise into a tool
        _log.warning("toollog: could not record pending call %s: %s", call.tool_uuid, exc)
    try:
        yield call
    except BaseException as exc:
        call.status = "error"
        call.attributes["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            _current_call.reset(token)
        except ValueError:  # exited in a different context; nothing to restore
            pass
        try:
            # record_tool goes open_db -> _maybe_sweep -> DELETE + full incremental_vacuum (engine
            # creation on the first call, then at most daily), with blocking lock retries. Run it in
            # a thread so that housekeeping never stalls the MCP server's event loop or blocks other
            # concurrent tool requests (same off-loop pattern reflect uses for its DB reads).
            await asyncio.to_thread(record_tool, db_path, call, retention_days=retention_days)
        except Exception as exc:  # noqa: BLE001 - telemetry must never raise into a tool
            _log.warning("toollog: could not record tool call %s: %s", call.tool_uuid, exc)


# --- records --------------------------------------------------------------------------------------


@dataclass
class TurnRecord:
    """One agent turn's ``turnlog`` row: concrete metrics plus free-form ``attributes``.

    Required identity: ``turn_uuid`` (parent-generated, the idempotency key), ``tool_uuid`` (the
    enclosing call), ``status``, ``created_at`` (ISO-8601 UTC). The model metrics are optional.
    ``sandbox`` is the resolved sandbox policy (:func:`sandbox_attributes`); ``attributes`` holds
    everything agent-specific and is stored as a queryable JSON blob.
    """

    turn_uuid: str
    tool_uuid: str
    status: str
    created_at: str
    duration_ms: int | None = None
    model: str | None = None
    requests: int | None = None
    tool_calls: int | None = None
    total_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    sandbox: dict[str, Any] | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def _values(self) -> dict[str, Any]:
        return {
            "turn_uuid": self.turn_uuid,
            "tool_uuid": self.tool_uuid,
            "status": self.status,
            "created_at": self.created_at,
            "duration_ms": self.duration_ms,
            "model": self.model,
            "requests": self.requests,
            "tool_calls": self.tool_calls,
            "total_tokens": self.total_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "sandbox": self.sandbox,
            # Drop empty attributes to NULL so a bare turn doesn't store "{}".
            "attributes": self.attributes or None,
        }


# The output-generation limit signals (see :func:`metrics_from_usage`): the soft warning fires when
# a single response's output reaches this fraction of the turn's per-request ``max_tokens``.
OUTPUT_SOFT_LIMIT_FRACTION = 0.8
OUTPUT_TRUNCATED_WARNING = "output truncated at max_tokens (finish_reason=length)"

# Child metrics that map onto turnlog columns, and the ones kept in ``attributes``.
_METRIC_COLUMNS = ("requests", "tool_calls", "total_tokens", *_TOKEN_COLUMNS)
# ``model_attempts`` / ``model_retry_last_error`` are the child's transient-retry activity;
# ``model_max_event_wait_seconds`` its longest wait for a stream event (read-timeout tuning data).
_METRIC_ATTRIBUTES = (
    "cache_hit_ratio",
    "soft_limit_hit",
    "warnings",
    "output_truncated",
    "model_attempts",
    "model_retry_last_error",
    "model_max_event_wait_seconds",
)


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def new_turn_record(
    *,
    status: str,
    model: str | None = None,
    metrics: Mapping[str, Any] | None = None,
    duration_ms: int | None = None,
    sandbox: dict[str, Any] | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> TurnRecord:
    """Build a :class:`TurnRecord` with a fresh uuid, the current UTC time and the call's uuid.

    The one constructor every turn producer uses. ``tool_uuid`` comes from the enclosing
    :func:`tool_call` scope (a fresh orphan uuid outside one). The child's ``metrics`` dict maps
    onto the concrete columns; its ``cache_hit_ratio`` / ``soft_limit_hit`` / ``warnings`` /
    ``output_truncated`` go to ``attributes`` (a caller value wins); its ``messages`` are NOT kept
    here (pass them to :func:`record_turn`). ``centaur_version`` is stamped; None/False/empty
    values are dropped.
    """
    call = current_tool_call()
    if call is not None:
        tool_uuid = call.tool_uuid
    else:
        tool_uuid = uuid.uuid4().hex
        _log.debug("toollog: turn recorded outside a tool_call scope (orphan %s)", tool_uuid)
    metrics = metrics or {}
    merged = {
        "centaur_version": CENTAUR_VERSION,
        **{k: metrics.get(k) for k in _METRIC_ATTRIBUTES},
        **(attributes or {}),
    }
    columns = {k: _int_or_none(metrics.get(k)) for k in _METRIC_COLUMNS}
    return TurnRecord(
        turn_uuid=uuid.uuid4().hex,
        tool_uuid=tool_uuid,
        status=status,
        created_at=_now(),
        duration_ms=duration_ms,
        model=model,
        sandbox=sandbox,
        attributes=_drop_empty(merged),
        **columns,
    )


def _usage_int(usage: Mapping[str, Any], key: str) -> int | None:
    return _int_or_none(usage.get(key))


def messages_to_rows(
    turn_uuid: str, created_at: str, messages: Iterable[Any] | None
) -> list[dict[str, Any]]:
    """Map a turn's serialized pydantic-ai messages (``all_messages_json``) onto messagelog rows.

    Pure and defensive (never raises): every key is looked up tolerantly, a missing one becomes
    NULL. A non-dict entry is skipped but still consumes its index, so later indices stay stable.
    """
    rows: list[dict[str, Any]] = []
    try:
        for index, message in enumerate(messages or []):
            if not isinstance(message, dict):
                continue
            usage = message.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            details = usage.get("details")
            details = details if isinstance(details, dict) else {}
            reasoning = _usage_int(usage, "output_reasoning_tokens") or _usage_int(
                details, "reasoning_tokens"
            )
            model_id = message.get("model_name") or message.get("model_id")
            timestamp, finish = message.get("timestamp"), message.get("finish_reason")
            parts = message.get("parts")
            rows.append(
                {
                    "turn_uuid": turn_uuid,
                    "message_index": index,
                    "created_at": created_at,
                    "kind": str(message["kind"]) if message.get("kind") else None,
                    "model_id": str(model_id) if model_id else None,
                    "timestamp": str(timestamp) if timestamp else None,
                    "finish_reason": str(finish) if finish else None,
                    "input_tokens": _usage_int(usage, "input_tokens"),
                    "output_tokens": _usage_int(usage, "output_tokens"),
                    "cache_read_tokens": _usage_int(usage, "cache_read_tokens"),
                    "cache_write_tokens": _usage_int(usage, "cache_write_tokens"),
                    "reasoning_tokens": reasoning,
                    "parts": parts if isinstance(parts, list) else None,
                }
            )
    except Exception as exc:  # noqa: BLE001 - defensive: a shape surprise never fails a record
        _log.debug("toollog: could not map messages for %s: %s", turn_uuid, exc)
    return rows


# --- engine + schema lifecycle --------------------------------------------------------------------

# One cached engine per DB path (SQLAlchemy's pool is thread-safe; caching avoids re-running the
# schema reconcile on every write), and when each last swept messagelog.
_engines: dict[str, Engine] = {}
_last_sweep: dict[str, float] = {}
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
        # check_same_thread=False is safe here: the pool hands a connection to one thread at a time,
        # and WAL permits concurrent readers with a writer.
        connect_args={"check_same_thread": False, "timeout": _BUSY_TIMEOUT_MS / 1000},
    )

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_conn: Any, _record: Any) -> None:
        cur = dbapi_conn.cursor()
        # auto_vacuum must be chosen before any table exists (a no-op on an existing file), so it
        # comes first, ahead of WAL and create_all.
        cur.execute("PRAGMA auto_vacuum=INCREMENTAL")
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
        label="toollog",
    )


def _sweep_messages(engine: Engine, retention_days: int) -> int:
    """Delete messagelog rows past retention (all of them at 0), then incrementally vacuum.

    Only ever touches ``messagelog``; returns the number of rows deleted. Raises on a DB failure so
    the caller (:func:`_maybe_sweep`) can retry sooner rather than suppress it — callers that must
    not fail (``open_db``) run it through :func:`_maybe_sweep`, which guards and never raises.
    """
    stmt = delete(messagelog)
    if retention_days > 0:
        cutoff = (datetime.now(UTC) - timedelta(days=retention_days)).isoformat()
        # ISO-8601 UTC strings from one formatter sort lexicographically.
        stmt = stmt.where(messagelog.c.created_at < cutoff)
    with engine.begin() as conn:
        deleted = conn.execute(stmt).rowcount or 0
    # Vacuum whenever pages are on the freelist, not only when THIS sweep deleted rows: a prior
    # vacuum that failed transiently (or a retention_days=0 process, which writes no messages so
    # later sweeps delete nothing) would otherwise leave freed pages stranded forever.
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        try:
            if cur.execute("PRAGMA freelist_count").fetchone()[0] > 0:
                # PRAGMA incremental_vacuum reclaims ONE page per VM step, so the statement must be
                # stepped to completion to free every page on the freelist. Driving a raw DBAPI
                # cursor fetchall() steps them all; SQLAlchemy's exec_driver_sql marks the pragma
                # result non-row-returning and closes it after the first step (reclaiming a single
                # page), and .fetchall() on that wrapper raises.
                cur.execute("PRAGMA incremental_vacuum")
                cur.fetchall()
                raw.commit()
        finally:
            cur.close()
    finally:
        raw.close()
    if deleted > 0:
        _log.info("toollog: swept %d messagelog rows", deleted)
    return int(deleted)


def _maybe_sweep(key: str, engine: Engine, retention_days: int) -> None:
    now = time.monotonic()
    with _engines_lock:
        last = _last_sweep.get(key)
        if last is not None and now - last < _SWEEP_INTERVAL_S:
            return
        _last_sweep[key] = now  # claim the slot so concurrent threads don't all sweep at once
    try:
        _sweep_messages(engine, retention_days)
    except Exception as exc:  # noqa: BLE001 - the sweep is housekeeping; never fail a caller
        # Release the claim on failure so the NEXT open retries, instead of waiting a full interval
        # on transient lock/IO errors (which would let expired rows outlive their retention window).
        with _engines_lock:
            if _last_sweep.get(key) == now:
                if last is None:
                    _last_sweep.pop(key, None)
                else:
                    _last_sweep[key] = last
        _log.warning("toollog: messagelog sweep failed: %s", exc)


def open_db(path: Path, *, message_retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS) -> Engine:
    """Return a ready-to-use engine for ``toollog.db``, creating/reconciling the schema once.

    Safe to call concurrently and repeatedly: the engine is cached per path, WAL allows a writer
    alongside readers, and the reconcile is idempotent. A file stamped below ``SCHEMA_VERSION`` is
    MIGRATED forward in place (rows preserved); only a file stamped NEWER than the code (a
    downgrade) is deleted and recreated. The messagelog retention sweep runs on engine creation
    and at most daily afterwards.
    """
    key = str(path)
    with _engines_lock:
        engine = _engines.get(key)
        if engine is None:
            _fresh, migrate_from = _dbmigrate.plan_schema(
                path, schema_version=SCHEMA_VERSION, log=_log, label="toollog"
            )
            engine = _make_engine(path)
            _reconcile_schema(engine, migrate_from=migrate_from)
            _engines[key] = engine
            _last_sweep.pop(key, None)
    _maybe_sweep(key, engine, message_retention_days)
    return engine


# --- writes ---------------------------------------------------------------------------------------


def _write(db_path: Path, retention_days: int, label: str, stmts: Sequence[Any]) -> bool:
    """Run ``(stmt, params)`` pairs in one transaction with a short lock retry. Never raises."""
    for attempt in range(_WRITE_RETRIES):
        try:
            engine = open_db(db_path, message_retention_days=retention_days)
            with engine.begin() as conn:
                for stmt, params in stmts:
                    if params is None:
                        conn.execute(stmt)
                    else:
                        conn.execute(stmt, params)
            return True
        except Exception as exc:  # noqa: BLE001 - telemetry must never raise into a tool
            if "locked" in str(exc).lower() and attempt < _WRITE_RETRIES - 1:
                time.sleep(_RETRY_SLEEP_S)
                continue
            _log.warning("toollog: could not record %s: %s", label, exc)
            return False
    return False


def record_pending(
    db_path: Path, call: ToolCall, *, retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS
) -> bool:
    """Insert the ``pending`` entry row for ``call`` (status lifecycle start). Best-effort.

    Written when the :func:`tool_call` scope opens, before the body runs. Idempotent on
    ``tool_uuid`` (``INSERT OR IGNORE``). The exit :func:`record_tool` upserts over it, so a clean
    exit leaves one
    ``ok``/``error`` row and a hard crash leaves the dangling ``pending`` one.
    """
    try:
        values = {
            "tool_uuid": call.tool_uuid,
            "tool": call.tool,
            "manifest_id": call.manifest_id,
            "status": STATUS_PENDING,
            "created_at": call.created_at,
            "attributes": {k: v for k, v in call.attributes.items() if v is not None} or None,
        }
        stmt = insert(toollog).prefix_with("OR IGNORE").values(**values)
    except Exception as exc:  # noqa: BLE001 - telemetry must never raise into a tool
        _log.warning("toollog: could not build pending row %s: %s", call.tool_uuid, exc)
        return False
    return _write(db_path, retention_days, f"pending call {call.tool_uuid}", [(stmt, None)])


def record_tool(
    db_path: Path, call: ToolCall, *, retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS
) -> bool:
    """Upsert the final ``toollog`` row for ``call`` (resolving its ``pending`` entry). Best-effort.

    Upserts on ``tool_uuid``: it updates the ``pending`` row :func:`record_pending` wrote at entry
    to the terminal status/result (and inserts if, exceptionally, the entry row was never written).
    ``status`` defaults to ``ok``. Never raises, returns success.
    """
    try:
        values = {
            "tool_uuid": call.tool_uuid,
            "tool": call.tool,
            "manifest_id": call.manifest_id,
            "status": call.status or "ok",
            "created_at": call.created_at,
            "duration_ms": call.timer.elapsed_ms(),
            "result": call.result,
            "attributes": {k: v for k, v in call.attributes.items() if v is not None} or None,
        }
        stmt = (
            sqlite_insert(toollog)
            .values(**values)
            .on_conflict_do_update(
                index_elements=["tool_uuid"],
                set_={
                    "tool": values["tool"],
                    "manifest_id": values["manifest_id"],
                    "status": values["status"],
                    "duration_ms": values["duration_ms"],
                    "result": values["result"],
                    "attributes": values["attributes"],
                },
            )
        )
    except Exception as exc:  # noqa: BLE001 - telemetry must never raise into a tool
        _log.warning("toollog: could not build tool row %s: %s", call.tool_uuid, exc)
        return False
    return _write(db_path, retention_days, f"tool call {call.tool_uuid}", [(stmt, None)])


def record_turn(
    db_path: Path,
    record: TurnRecord,
    *,
    messages: Iterable[Any] | None = None,
    retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS,
) -> bool:
    """Insert one ``turnlog`` row plus its ``messagelog`` rows, in one transaction.

    Best-effort and non-fatal: never raises, returns success. Idempotent on ``turn_uuid`` and
    ``(turn_uuid, message_index)`` via ``INSERT OR IGNORE``. With ``retention_days == 0`` no
    messagelog rows are written (the turnlog row still is).
    """
    stmts: list[tuple[Any, Any]] = [
        (insert(turnlog).prefix_with("OR IGNORE").values(**record._values()), None)
    ]
    if retention_days != 0:
        rows = messages_to_rows(record.turn_uuid, record.created_at, messages)
        if rows:
            stmts.append((insert(messagelog).prefix_with("OR IGNORE"), rows))
    return _write(db_path, retention_days, f"turn {record.turn_uuid}", stmts)


def record_turn_safe(
    db_path: Path,
    *,
    status: str,
    model: str | None,
    duration_ms: int | None,
    attributes: Mapping[str, Any] | Callable[[], Mapping[str, Any]],
    metrics: Mapping[str, Any] | None = None,
    sandbox: dict[str, Any] | Callable[[], dict[str, Any] | None] | None = None,
    retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS,
    ready: bool | None = None,
) -> None:
    """Build and persist one turn (plus its messages) best-effort: never raises.

    The one turn writer every workflow uses. ``attributes`` and ``sandbox`` may be values or
    zero-arg builders; a builder runs inside the same guard, so a failing assembly is swallowed
    like a failing write. ``ready`` (when not None) is set after the record is built, because
    :func:`new_turn_record` drops False values and a not-ready verdict is a signal worth keeping.
    """
    try:
        metrics = metrics or {}
        record = new_turn_record(
            status=status,
            model=model,
            metrics=metrics,
            duration_ms=duration_ms,
            sandbox=sandbox() if callable(sandbox) else sandbox,
            attributes=attributes() if callable(attributes) else attributes,
        )
        if ready is not None:
            record.attributes["ready"] = ready
        record_turn(
            db_path, record, messages=metrics.get("messages"), retention_days=retention_days
        )
    except Exception:  # noqa: BLE001 - telemetry is best-effort; never fail the tool over it
        pass


# --- reads ----------------------------------------------------------------------------------------


def _rows(db_path: Path, stmt: Any, retention_days: int) -> list[dict[str, Any]]:
    engine = open_db(db_path, message_retention_days=retention_days)
    with engine.connect() as conn:
        return [dict(row) for row in conn.execute(stmt).mappings()]


def tool_rows_for_manifest(
    db_path: Path,
    manifest_id: str,
    *,
    retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS,
) -> list[dict[str, Any]]:
    """The ``toollog`` rows for a task (oldest first), via the indexed ``manifest_id`` column.

    The work-state projection's hot-path read (``WHERE manifest_id = ?``). Returns ``[]`` when the
    DB is absent, so a caller with no telemetry yet still gets an empty event stream, not an error.
    """
    if not db_path.exists():
        return []
    stmt = (
        select(toollog)
        .where(toollog.c.manifest_id == manifest_id)
        .order_by(toollog.c.created_at.asc(), toollog.c.id.asc())
    )
    return _rows(db_path, stmt, retention_days)


def turns_for(
    db_path: Path,
    tool_uuids: Iterable[str],
    *,
    retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS,
) -> list[dict[str, Any]]:
    """The ``turnlog`` rows of the given calls (oldest first), with ``tool`` joined from toollog.

    An orphan turn (no toollog parent) is still returned, with ``tool`` ``None``. ``[]`` if no DB.
    """
    uuids = list(tool_uuids)
    if not db_path.exists() or not uuids:
        return []
    stmt = (
        select(turnlog, toollog.c.tool)
        .select_from(turnlog.outerjoin(toollog, turnlog.c.tool_uuid == toollog.c.tool_uuid))
        .where(turnlog.c.tool_uuid.in_(uuids))
        .order_by(turnlog.c.created_at.asc(), turnlog.c.id.asc())
    )
    return _rows(db_path, stmt, retention_days)


def messages_for(
    db_path: Path, turn_uuid: str, *, retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS
) -> list[dict[str, Any]]:
    """One turn's ``messagelog`` rows ordered by ``message_index``; ``[]`` if no DB."""
    if not db_path.exists():
        return []
    stmt = (
        select(messagelog)
        .where(messagelog.c.turn_uuid == turn_uuid)
        .order_by(messagelog.c.message_index.asc())
    )
    return _rows(db_path, stmt, retention_days)


def turns_with_messages(
    db_path: Path,
    tool_uuids: Iterable[str],
    *,
    retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS,
) -> set[str]:
    """The ``turn_uuid``s, among the given calls' turns, that have messagelog rows."""
    uuids = list(tool_uuids)
    if not db_path.exists() or not uuids:
        return set()
    stmt = (
        select(turnlog.c.turn_uuid)
        .where(turnlog.c.tool_uuid.in_(uuids))
        .where(turnlog.c.turn_uuid.in_(select(messagelog.c.turn_uuid)))
    )
    return {str(r["turn_uuid"]) for r in _rows(db_path, stmt, retention_days)}


# --- child-side + attribute helpers ---------------------------------------------------------------


def metrics_from_usage(
    usage: Any,
    *,
    warnings: list[str] | None = None,
    truncated: bool = False,
    peak_output_tokens: int | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Build the child-side metrics dict from a pydantic-ai ``RunUsage``-like object.

    Called in the sandboxed child, where the typed run object lives. Tolerant of missing attributes
    so it never fails the turn: each field is read defensively. The parent maps the counts onto the
    :class:`TurnRecord` columns (see :func:`new_turn_record`).

    Two output-generation limit signals ride the ``warnings`` list (a distinct axis from the
    request-count ``soft_limit_hit``, which this function never sets: the child's
    ``_write_metrics`` adds it from the run's request count against the turn's soft limit):
    ``truncated`` (any of this run's responses ended
    ``finish_reason='length'``) sets ``output_truncated`` and a loud truncation warning; and a soft
    warning when ``peak_output_tokens`` (the largest single-response output of the run) reaches
    :data:`OUTPUT_SOFT_LIMIT_FRACTION` of the per-request ``max_tokens``. An unknown (None/0) cap
    or peak skips the soft warning rather than fabricating a denominator.
    """

    def num(attr: str) -> Any:
        try:
            return getattr(usage, attr)
        except Exception:  # noqa: BLE001 - defensive: metrics must never fail a turn
            return None

    notes = list(warnings or [])
    metrics: dict[str, Any] = {
        "requests": num("requests"),
        "tool_calls": num("tool_calls"),
        "input_tokens": num("input_tokens"),
        "output_tokens": num("output_tokens"),
        "total_tokens": num("total_tokens"),
        "reasoning_tokens": num("output_reasoning_tokens"),
        "cache_hit_ratio": num("cache_hit_ratio"),
        "cache_read_tokens": num("cache_read_tokens"),
        "cache_write_tokens": num("cache_write_tokens"),
        "warnings": notes,
    }
    if truncated:
        metrics["output_truncated"] = True
        notes.append(OUTPUT_TRUNCATED_WARNING)
    if (
        isinstance(max_tokens, int)
        and max_tokens > 0
        and isinstance(peak_output_tokens, int)
        and peak_output_tokens >= OUTPUT_SOFT_LIMIT_FRACTION * max_tokens
    ):
        pct = round(100 * peak_output_tokens / max_tokens)
        notes.append(f"output used {pct}% of max_tokens budget ({peak_output_tokens}/{max_tokens})")
    return metrics


def sandbox_attributes(
    policy: Any,
    *,
    derived_hosts: tuple[str, ...] = (),
    deps_root: Path | None = None,
    java_home: Path | None = None,
    maven_settings: bool = False,
    host_config_reused: Sequence[str] = (),
    host: Any = None,
) -> dict[str, Any] | None:
    """The resolved sandbox policy as a turnlog ``sandbox`` blob (queryable), or None.

    Records what the turn's sandbox actually enforced: the full reachable host set (derived hosts
    the runner always allows + the operator-additive ``egress_allow``), whether egress was opened
    entirely (the escape hatch — so an allow-all run is never silent), and the loopback ports. For
    implement/verify turns it also records the build env: the repo's ``__deps__`` cache root, the
    granted ``JAVA_HOME``, whether a Maven ``settings.xml`` was staged, and the NAMES of the
    ecosystems whose host config was reused (never any file contents, repo ids, URLs or credential
    values).
    ``host_os`` / ``host_providers`` name the host profile the grants came from.

    Best-effort: a shape mismatch returns None rather than failing the (already best-effort) record.
    """
    try:
        if policy is None:
            return None
        allow_all = bool(getattr(policy, "allow_all_egress", False))
        egress = tuple(getattr(policy, "egress_allow", ()) or ())
        ports = list(getattr(policy, "loopback_ports", ()) or ())
        hosts: list[str] = []
        for host in (*derived_hosts, *egress):
            if host and host not in hosts:
                hosts.append(host)
        return {
            "allow_all_egress": allow_all,
            "allowed_hosts": None if allow_all else hosts,
            "loopback_ports": ports,
            "deps_root": str(deps_root) if deps_root is not None else None,
            "java_home": str(java_home) if java_home is not None else None,
            "maven_settings": bool(maven_settings),
            "host_config_reused": list(host_config_reused),
            "host_os": getattr(host, "os_name", None),
            "host_providers": list(getattr(host, "providers", ()) or ()),
        }
    except Exception:  # noqa: BLE001 - telemetry shape is best-effort; never fail the record
        return None


@dataclass
class TurnTimer:
    """Monotonic wall-clock timer for one turn or call; ``elapsed_ms`` is read after it ends."""

    _start: float = field(default_factory=time.monotonic)

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self._start) * 1000)
