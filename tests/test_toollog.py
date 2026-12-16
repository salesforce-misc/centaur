"""Tests for the toollog/turnlog/messagelog DB (``src/centaur/toollog.py``).

The three tables are joined by UUID: one ``toollog`` row per MCP tool call, one ``turnlog`` row per
agent turn (carrying the call's ``tool_uuid``), and one ``messagelog`` row per pydantic-ai message
(the only table with a retention limit).
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any

import pytest

try:
    from _toollog_read import recent_tools
    from centaur import toollog
except (
    ImportError
):  # pre-implementation guard: fail per-test, not at collection. Drop once shipped.
    toollog = None  # type: ignore[assignment]


# --- message fixtures (serialized pydantic-ai shape, pinned at 2.68.0) ----------------------------

_REQUEST_MESSAGE: dict[str, Any] = {
    "parts": [{"content": "hi", "timestamp": "2026-11-26T20:12:54Z", "part_kind": "user-prompt"}],
    "timestamp": None,
    "instructions": None,
    "kind": "request",
}

_RESPONSE_MESSAGE: dict[str, Any] = {
    "parts": [{"content": "done", "part_kind": "text"}],
    "usage": {
        "input_tokens": 10,
        "cache_write_tokens": 2,
        "cache_read_tokens": 3,
        "output_tokens": 5,
        "output_reasoning_tokens": 1,
        "details": {"reasoning_tokens": 1},
    },
    "model_name": "claude-x",
    "timestamp": "2026-11-26T20:12:54Z",
    "kind": "response",
    "finish_reason": "stop",
}


def _rec(uuid: str, **kw: Any) -> toollog.TurnRecord:
    """A TurnRecord with a caller-supplied turn_uuid (so idempotency/ordering can be pinned)."""
    attributes = kw.pop("attributes", {})
    return toollog.TurnRecord(
        turn_uuid=uuid,
        tool_uuid=kw.pop("tool_uuid", "call-1"),
        status=kw.pop("status", "ok"),
        created_at=kw.pop("created_at", "2026-11-19T00:00:00+00:00"),
        attributes=attributes,
        **kw,
    )


# --- schema --------------------------------------------------------------------------------------


def test_fresh_db_has_three_tables_with_expected_columns(tmp_path: Path) -> None:
    from sqlalchemy import inspect, text

    db = tmp_path / "toollog.db"
    engine = toollog.open_db(db)
    insp = inspect(engine)
    assert {"toollog", "turnlog", "messagelog"} <= set(insp.get_table_names())

    toollog_cols = {c["name"] for c in insp.get_columns("toollog")}
    assert {
        "id",
        "tool_uuid",
        "tool",
        "manifest_id",
        "status",
        "created_at",
        "duration_ms",
        "result",
        "attributes",
    } <= toollog_cols

    turn_cols = {c["name"] for c in insp.get_columns("turnlog")}
    assert {
        "id",
        "turn_uuid",
        "tool_uuid",
        "created_at",
        "duration_ms",
        "status",
        "model",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
        "requests",
        "tool_calls",
        "total_tokens",
        "sandbox",
        "attributes",
    } <= turn_cols
    # The join supplies tool; there is no per-turn tool column.
    assert "tool" not in turn_cols

    msg_cols = {c["name"] for c in insp.get_columns("messagelog")}
    assert {
        "id",
        "turn_uuid",
        "message_index",
        "created_at",
        "kind",
        "model_id",
        "timestamp",
        "finish_reason",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
        "parts",
    } <= msg_cols

    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA auto_vacuum")).scalar() == 2  # INCREMENTAL
        assert conn.execute(text("PRAGMA user_version")).scalar() == 1
    assert "ix_toollog_manifest_id" in {i["name"] for i in insp.get_indexes("toollog")}


def test_messagelog_has_unique_turn_and_index(tmp_path: Path) -> None:
    from sqlalchemy import inspect

    engine = toollog.open_db(tmp_path / "toollog.db")
    insp = inspect(engine)
    uniques = insp.get_unique_constraints("messagelog")
    pairs = [set(u["column_names"]) for u in uniques]
    # Either an explicit unique constraint or a unique index over the pair.
    index_pairs = [set(i["column_names"]) for i in insp.get_indexes("messagelog") if i["unique"]]
    assert {"turn_uuid", "message_index"} in pairs or {"turn_uuid", "message_index"} in index_pairs


def test_open_db_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    assert toollog.open_db(db) is toollog.open_db(db)


@pytest.mark.parametrize("stamp", [2, 99])
def test_newer_than_code_version_recreates_schema(tmp_path: Path, stamp: int) -> None:
    # A DB stamped NEWER than the code is deleted and recreated empty at version 1 with incremental
    # auto_vacuum. Stamp 2 is what an existing pre-reset install has; 99 is a genuine downgrade.
    import sqlalchemy as sa

    db = tmp_path / "toollog.db"
    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    with eng.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE turns (id INTEGER PRIMARY KEY, legacy TEXT)")
        conn.exec_driver_sql(f"PRAGMA user_version = {stamp}")
    eng.dispose()
    toollog._engines.clear()

    engine = toollog.open_db(db)
    insp = sa.inspect(engine)
    names = set(insp.get_table_names())
    assert {"toollog", "turnlog", "messagelog"} <= names
    assert "turns" not in names
    with engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA user_version").scalar() == 1
        assert conn.exec_driver_sql("PRAGMA auto_vacuum").scalar() == 2
    toollog._engines.clear()


def test_probe_keeps_unstamped_db_and_never_creates_a_file(tmp_path: Path) -> None:
    # A user_version of 0 means "not yet stamped" (a concurrent first-time create in progress), not
    # "stale": the probe must adopt it, never delete it. And the read-only probe must never itself
    # create the file it is probing. The probe logic lives in _dbmigrate.plan_schema, driven by
    # open_db; assert both the plan and that open_db adopts the live file's row (never wipes it).
    import sqlalchemy as sa

    db = tmp_path / "toollog.db"
    # An existing toollog file with a row but user_version still 0 (mid-create window).
    eng = sa.create_engine(f"sqlite:///{db}", future=True)
    with eng.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE toollog (id INTEGER PRIMARY KEY, tool_uuid TEXT, tool TEXT, "
            "status TEXT, created_at TEXT, attributes TEXT)"
        )
        conn.exec_driver_sql(
            "INSERT INTO toollog (tool_uuid, tool, status, created_at) "
            "VALUES ('keep-me', 'centaur_plan', 'ok', '2026-01-01T00:00:00+00:00')"
        )
        assert conn.exec_driver_sql("PRAGMA user_version").scalar() == 0
    eng.dispose()

    # Unstamped -> adopt, do not delete (and no migration to run from an unstamped file).
    fresh, migrate_from = toollog._dbmigrate.plan_schema(
        db, schema_version=toollog.SCHEMA_VERSION, log=toollog._log, label="toollog"
    )
    assert fresh is False
    assert migrate_from is None
    assert db.exists()

    # open_db adopts the live file (idempotent reconcile): the pre-existing row survives.
    toollog._engines.clear()
    engine = toollog.open_db(db)
    with engine.connect() as conn:
        kept = conn.exec_driver_sql("SELECT tool_uuid FROM toollog").fetchall()
    assert [r[0] for r in kept] == ["keep-me"]
    toollog._engines.clear()

    # The probe opens read-only, so probing a non-existent path must not create it.
    missing = tmp_path / "nope.db"
    fresh_missing, _ = toollog._dbmigrate.plan_schema(
        missing, schema_version=toollog.SCHEMA_VERSION, log=toollog._log, label="toollog"
    )
    assert fresh_missing is True  # absent -> will be created fresh by open_db
    assert not missing.exists()


# --- tool_call scope -----------------------------------------------------------------------------


async def test_tool_call_writes_one_toollog_row_on_success(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    async with toollog.tool_call(
        db, "centaur_plan", manifest_id="task-1", attributes={"task_id": "task-1"}
    ) as call:
        call.result = {"status": "ok", "value": 7}
        call.status = "ok"
        uuid = call.tool_uuid
    rows = recent_tools(db)
    # The pending entry row is upserted to one ok row (not two rows) on a clean exit.
    assert len(rows) == 1
    row = rows[0]
    assert row["tool_uuid"] == uuid and uuid
    assert row["tool"] == "centaur_plan"
    assert row["status"] == "ok"
    assert row["manifest_id"] == "task-1"
    assert row["result"] == {"status": "ok", "value": 7}
    assert row["attributes"]["task_id"] == "task-1"
    assert row["duration_ms"] is not None


async def test_tool_call_writes_a_pending_row_at_entry(tmp_path: Path) -> None:
    # The lifecycle: a ``pending`` row exists while the body runs (so a hard crash leaves it), then
    # it is updated to ``ok`` at exit. manifest_id is set on both.
    db = tmp_path / "toollog.db"
    async with toollog.tool_call(db, "centaur_implement", manifest_id="task-2") as call:
        mid_run = recent_tools(db)
        assert len(mid_run) == 1
        assert mid_run[0]["status"] == "pending"
        assert mid_run[0]["manifest_id"] == "task-2"
        assert mid_run[0]["tool_uuid"] == call.tool_uuid
        call.result = {"ok": True}
        call.status = "ok"
    final = recent_tools(db)
    assert len(final) == 1  # upserted in place, not a second row
    assert final[0]["status"] == "ok"
    assert final[0]["result"] == {"ok": True}


async def test_tool_call_error_upserts_pending_to_error(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    with pytest.raises(RuntimeError, match="boom"):
        async with toollog.tool_call(db, "centaur_implement", manifest_id="task-3"):
            raise RuntimeError("boom")
    rows = recent_tools(db)
    assert len(rows) == 1  # the pending row became the error row (no dangling pending)
    assert rows[0]["status"] == "error"
    assert rows[0]["manifest_id"] == "task-3"
    assert "boom" in rows[0]["attributes"]["error"]


def test_tool_rows_for_manifest_filters_by_indexed_column(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"

    def tool(uuid: str, name: str, manifest_id: str | None, created_at: str) -> None:
        toollog.record_tool(
            db,
            toollog.ToolCall(
                tool_uuid=uuid,
                tool=name,
                created_at=created_at,
                timer=toollog.TurnTimer(),
                manifest_id=manifest_id,
                status="ok",
                result={},
                attributes={},
            ),
        )

    tool("b", "centaur_implement", "task-1", "2026-11-19T00:00:02+00:00")
    tool("a", "centaur_plan", "task-1", "2026-11-19T00:00:01+00:00")
    tool("other", "centaur_plan", "task-2", "2026-11-19T00:00:03+00:00")
    tool("orphan", "centaur_preflight", None, "2026-11-19T00:00:04+00:00")

    rows = toollog.tool_rows_for_manifest(db, "task-1")
    assert [r["tool_uuid"] for r in rows] == ["a", "b"]  # oldest first, only task-1


def test_tool_rows_for_manifest_empty_without_db(tmp_path: Path) -> None:
    assert toollog.tool_rows_for_manifest(tmp_path / "nope.db", "task-1") == []


async def test_tool_call_defaults_status_to_ok(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    async with toollog.tool_call(db, "centaur_verify") as call:
        call.result = {"ok": True}
    assert recent_tools(db)[0]["status"] == "ok"


async def test_tool_call_records_error_and_reraises(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    with pytest.raises(RuntimeError, match="boom"):
        async with toollog.tool_call(db, "centaur_land"):
            raise RuntimeError("boom")
    rows = recent_tools(db)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert "boom" in rows[0]["attributes"]["error"]
    assert "RuntimeError" in rows[0]["attributes"]["error"]


async def test_tool_call_record_failure_never_breaks_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> bool:
        raise RuntimeError("db down")

    monkeypatch.setattr(toollog, "record_tool", boom)
    # The scope body still completes and returns normally; the best-effort write is swallowed.
    async with toollog.tool_call(tmp_path / "toollog.db", "centaur_plan") as call:
        call.result = {"ok": True}


# --- new_turn_record carries the scope's tool_uuid -----------------------------------------------


async def test_new_turn_record_inside_scope_carries_tool_uuid(tmp_path: Path) -> None:
    async with toollog.tool_call(tmp_path / "toollog.db", "centaur_plan") as call:
        rec = toollog.new_turn_record(status="ok")
        assert rec.tool_uuid == call.tool_uuid
        assert toollog.current_tool_call() is call


def test_new_turn_record_outside_scope_gets_orphan_uuid() -> None:
    assert toollog.current_tool_call() is None
    rec = toollog.new_turn_record(status="ok")
    assert rec.tool_uuid
    assert len(rec.turn_uuid) == 32


def test_new_turn_record_maps_metrics_to_columns_and_stamps_version() -> None:
    metrics = {
        "requests": 4,
        "tool_calls": 3,
        "total_tokens": 1200,
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_read_tokens": 800,
        "cache_write_tokens": 150,
        "reasoning_tokens": 12,
        "cache_hit_ratio": 0.8,
        "warnings": ["URGENT"],
    }
    rec = toollog.new_turn_record(status="ok", model="claude-opus", metrics=metrics)
    assert rec.model == "claude-opus"
    assert rec.requests == 4
    assert rec.tool_calls == 3
    assert rec.total_tokens == 1200
    assert rec.input_tokens == 1000
    assert rec.output_tokens == 200
    assert rec.cache_read_tokens == 800
    assert rec.cache_write_tokens == 150
    assert rec.reasoning_tokens == 12
    # Non-column metrics stay in attributes.
    assert rec.attributes["cache_hit_ratio"] == 0.8
    assert rec.attributes["warnings"] == ["URGENT"]
    assert rec.attributes["centaur_version"] == toollog.CENTAUR_VERSION


def test_new_turn_record_drops_empty_values() -> None:
    rec = toollog.new_turn_record(
        status="ok", attributes={"mode": "draft", "error": None, "warmup_skipped": False}
    )
    assert rec.attributes == {"mode": "draft", "centaur_version": toollog.CENTAUR_VERSION}


# --- record_turn + messagelog --------------------------------------------------------------------


def test_record_turn_writes_turn_and_message_rows(tmp_path: Path) -> None:
    from sqlalchemy import select

    db = tmp_path / "toollog.db"
    rec = _rec("turn-1")
    ok = toollog.record_turn(
        db, rec, messages=[_REQUEST_MESSAGE, _RESPONSE_MESSAGE], retention_days=14
    )
    assert ok is True

    engine = toollog.open_db(db, message_retention_days=14)
    with engine.connect() as conn:
        turns = list(conn.execute(select(toollog.turnlog)).mappings())
        msgs = list(
            conn.execute(
                select(toollog.messagelog).order_by(toollog.messagelog.c.message_index)
            ).mappings()
        )
    assert len(turns) == 1
    assert len(msgs) == 2
    assert [m["message_index"] for m in msgs] == [0, 1]
    assert msgs[0]["kind"] == "request"
    assert msgs[1]["kind"] == "response"
    assert msgs[1]["model_id"] == "claude-x"
    assert msgs[1]["finish_reason"] == "stop"
    assert msgs[1]["input_tokens"] == 10
    assert msgs[1]["output_tokens"] == 5
    assert msgs[1]["cache_read_tokens"] == 3
    assert msgs[1]["cache_write_tokens"] == 2
    assert msgs[1]["reasoning_tokens"] == 1
    assert msgs[0]["parts"] == _REQUEST_MESSAGE["parts"]


def test_record_turn_is_idempotent(tmp_path: Path) -> None:
    from sqlalchemy import func, select

    db = tmp_path / "toollog.db"
    msgs = [_REQUEST_MESSAGE, _RESPONSE_MESSAGE]
    assert toollog.record_turn(db, _rec("dup"), messages=msgs, retention_days=14)
    # same uuid: no duplicates
    assert toollog.record_turn(db, _rec("dup"), messages=msgs, retention_days=14)
    engine = toollog.open_db(db, message_retention_days=14)
    with engine.connect() as conn:
        turn_n = conn.execute(select(func.count()).select_from(toollog.turnlog)).scalar()
        msg_n = conn.execute(select(func.count()).select_from(toollog.messagelog)).scalar()
    assert turn_n == 1
    assert msg_n == 2


def test_record_turn_does_not_store_messages_or_tokens_in_attributes(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    rec = toollog.new_turn_record(
        status="ok",
        model="m",
        metrics={"input_tokens": 5, "total_tokens": 7},
        attributes={"stage": "implement"},
    )
    rec.tool_uuid = "call-x"
    toollog.record_turn(db, rec, messages=[_REQUEST_MESSAGE, _RESPONSE_MESSAGE])
    turns = toollog.turns_for(db, ["call-x"])
    assert len(turns) == 1
    attrs = turns[0]["attributes"] or {}
    assert "messages" not in attrs
    assert "input_tokens" not in attrs
    assert "total_tokens" not in attrs


def test_record_turn_returns_false_on_bad_path(tmp_path: Path) -> None:
    bad = tmp_path / "dir_as_db"
    bad.mkdir()
    assert toollog.record_turn(bad, _rec("x")) is False


def test_record_tool_returns_false_on_bad_path(tmp_path: Path) -> None:
    bad = tmp_path / "dir_as_db"
    bad.mkdir()
    call = toollog.ToolCall(
        tool_uuid="c1",
        tool="centaur_plan",
        created_at="2026-11-19T00:00:00+00:00",
        timer=toollog.TurnTimer(),
        status="ok",
        result={"ok": True},
        attributes={},
    )
    assert toollog.record_tool(bad, call) is False


def test_concurrent_record_turn_writes_all_rows(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    toollog.open_db(db)

    def write(i: int) -> bool:
        return toollog.record_turn(db, _rec(f"turn-{i}", requests=i))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(write, range(50)))
    assert all(results)
    assert len(toollog.turns_for(db, ["call-1"])) == 50


# --- messages_to_rows is pure + defensive --------------------------------------------------------


def test_messages_to_rows_basic_shape() -> None:
    rows = toollog.messages_to_rows(
        "turn-1", "2026-11-19T00:00:00+00:00", [_REQUEST_MESSAGE, _RESPONSE_MESSAGE]
    )
    assert [r["message_index"] for r in rows] == [0, 1]
    assert all(r["turn_uuid"] == "turn-1" for r in rows)
    assert all(r["created_at"] == "2026-11-19T00:00:00+00:00" for r in rows)
    assert rows[0]["kind"] == "request"
    assert rows[1]["kind"] == "response"
    assert rows[1]["model_id"] == "claude-x"
    assert rows[1]["input_tokens"] == 10
    assert rows[1]["reasoning_tokens"] == 1


def test_messages_to_rows_handles_malformed_entries() -> None:
    messages = [
        "not-a-dict",
        {"kind": "request"},  # missing parts
        {"kind": "response", "parts": [{"part_kind": "text", "content": "x"}]},  # missing usage
    ]
    rows = toollog.messages_to_rows("turn-1", "2026-11-19T00:00:00+00:00", messages)
    # The non-dict entry is skipped but its index is used up, so later indices stay stable.
    indices = {r["message_index"] for r in rows}
    assert 0 not in indices
    assert {1, 2} <= indices
    by_index = {r["message_index"]: r for r in rows}
    assert by_index[1].get("input_tokens") is None  # missing usage -> NULL
    assert by_index[2]["parts"] == [{"part_kind": "text", "content": "x"}]


def test_messages_to_rows_never_raises() -> None:
    assert toollog.messages_to_rows("t", "2026-11-19T00:00:00+00:00", None) == []
    assert toollog.messages_to_rows("t", "2026-11-19T00:00:00+00:00", []) == []


# --- retention sweep -----------------------------------------------------------------------------


def _seed_message(db: Path, turn_uuid: str, created_at: str) -> None:
    from sqlalchemy import insert

    engine = toollog.open_db(db)
    with engine.begin() as conn:
        conn.execute(
            insert(toollog.messagelog).values(
                turn_uuid=turn_uuid,
                message_index=0,
                created_at=created_at,
                kind="request",
                parts=[{"content": "x"}],
            )
        )


def test_sweep_deletes_old_messages_keeps_new(tmp_path: Path) -> None:
    from sqlalchemy import func, select

    db = tmp_path / "toollog.db"
    toollog.open_db(db, message_retention_days=14)
    # A toollog row and turnlog row must survive the sweep untouched.
    toollog.record_tool(
        db,
        toollog.ToolCall(
            tool_uuid="c1",
            tool="centaur_plan",
            created_at="2000-01-01T00:00:00+00:00",
            timer=toollog.TurnTimer(),
            status="ok",
            result={"ok": True},
            attributes={},
        ),
    )
    toollog.record_turn(db, _rec("t-old", created_at="2000-01-01T00:00:00+00:00"))
    _seed_message(db, "t-old", "2000-01-01T00:00:00+00:00")
    _seed_message(db, "t-new", "2999-01-01T00:00:00+00:00")

    toollog._engines.clear()
    # Re-open to trigger the sweep.
    engine = toollog.open_db(db, message_retention_days=14)
    with engine.connect() as conn:
        remaining = [r[0] for r in conn.execute(select(toollog.messagelog.c.turn_uuid)).fetchall()]
        tool_n = conn.execute(select(func.count()).select_from(toollog.toollog)).scalar()
        turn_n = conn.execute(select(func.count()).select_from(toollog.turnlog)).scalar()
    assert remaining == ["t-new"]  # old swept, new kept
    assert tool_n == 1 and turn_n == 1  # sweep never touches toollog/turnlog
    toollog._engines.clear()


def test_sweep_reclaims_freed_pages(tmp_path: Path) -> None:
    # Regression: PRAGMA incremental_vacuum frees ONE page per VM step, so the statement must be
    # stepped to completion. A single exec that stops after the first step (or one that errors on
    # .fetchall()) leaves the swept pages on the freelist, so the file never shrinks.
    import datetime as dt
    import sqlite3

    from sqlalchemy import insert

    db = tmp_path / "toollog.db"
    engine = toollog.open_db(db, message_retention_days=14)
    old = (dt.datetime.now(dt.UTC) - dt.timedelta(days=100)).isoformat()
    # Seed enough bulky rows to span many pages so reclamation is unambiguous.
    with engine.begin() as conn:
        for i in range(600):
            conn.execute(
                insert(toollog.messagelog).values(
                    turn_uuid=f"t{i}",
                    message_index=0,
                    created_at=old,
                    kind="response",
                    parts=[{"content": "y" * 500}],
                )
            )

    def page_stats() -> tuple[int, int]:
        raw = sqlite3.connect(db)
        try:
            freelist = raw.execute("PRAGMA freelist_count").fetchone()[0]
            pages = raw.execute("PRAGMA page_count").fetchone()[0]
        finally:
            raw.close()
        return freelist, pages

    _, pages_before = page_stats()
    deleted = toollog._sweep_messages(engine, 14)
    freelist_after, pages_after = page_stats()

    assert deleted == 600
    assert freelist_after == 0  # every freed page was reclaimed, not left on the freelist
    assert pages_after < pages_before  # the file actually shrank
    toollog._engines.clear()


def test_sweep_reclaims_stranded_pages_even_when_nothing_deleted(tmp_path: Path) -> None:
    # A prior failed vacuum (or a retention_days=0 process that writes no messages) can leave pages
    # on the freelist. A later sweep that deletes nothing must still reclaim them: the vacuum is
    # gated on freelist_count, not on this sweep's delete count.
    import datetime as dt
    import sqlite3

    from sqlalchemy import delete, insert

    db = tmp_path / "toollog.db"
    engine = toollog.open_db(db, message_retention_days=14)
    old = (dt.datetime.now(dt.UTC) - dt.timedelta(days=100)).isoformat()
    with engine.begin() as conn:
        for i in range(600):
            conn.execute(
                insert(toollog.messagelog).values(
                    turn_uuid=f"t{i}",
                    message_index=0,
                    created_at=old,
                    kind="response",
                    parts=[{"content": "y" * 500}],
                )
            )
    # Delete rows WITHOUT vacuuming, stranding pages on the freelist (simulates a prior failure).
    with engine.begin() as conn:
        conn.execute(delete(toollog.messagelog))

    raw = sqlite3.connect(db)
    try:
        assert raw.execute("PRAGMA freelist_count").fetchone()[0] > 0
    finally:
        raw.close()

    # This sweep deletes nothing (already empty) but must still reclaim the stranded pages.
    deleted = toollog._sweep_messages(engine, 14)
    assert deleted == 0
    raw = sqlite3.connect(db)
    try:
        assert raw.execute("PRAGMA freelist_count").fetchone()[0] == 0
    finally:
        raw.close()
    toollog._engines.clear()


def test_failed_sweep_does_not_block_next_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # _maybe_sweep claims a daily slot, but a FAILED sweep must release the claim so the next open
    # retries instead of waiting a full interval (which would let expired rows outlive retention).
    db = tmp_path / "toollog.db"
    engine = toollog.open_db(db)  # first sweep succeeds on the empty DB
    key = str(db)

    calls = {"n": 0}
    real = toollog._sweep_messages

    def flaky(eng: object, days: int) -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient lock")
        return real(eng, days)  # type: ignore[arg-type]

    monkeypatch.setattr(toollog, "_sweep_messages", flaky)
    toollog._last_sweep.pop(key, None)  # pretend the interval elapsed
    toollog._maybe_sweep(key, engine, 14)  # fails -> claim released, never raises
    assert key not in toollog._last_sweep  # no stale claim blocking the next attempt
    toollog._maybe_sweep(key, engine, 14)  # retries immediately
    assert calls["n"] == 2
    toollog._engines.clear()


def test_retention_zero_deletes_all_messages_and_blocks_new_writes(tmp_path: Path) -> None:
    from sqlalchemy import func, select

    db = tmp_path / "toollog.db"
    toollog.open_db(db, message_retention_days=0)
    _seed_message(db, "t-future", "2999-01-01T00:00:00+00:00")

    toollog._engines.clear()
    engine = toollog.open_db(db, message_retention_days=0)
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(toollog.messagelog)).scalar() == 0

    # With retention 0 a new turn writes the turnlog row but no messagelog rows.
    toollog.record_turn(
        db, _rec("t2"), messages=[_REQUEST_MESSAGE, _RESPONSE_MESSAGE], retention_days=0
    )
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(toollog.turnlog)).scalar() == 1
        assert conn.execute(select(func.count()).select_from(toollog.messagelog)).scalar() == 0
    toollog._engines.clear()


def test_sweep_failure_never_breaks_open_or_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "toollog.db"
    monkeypatch.setattr(
        toollog, "_sweep_messages", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sweep"))
    )
    engine = toollog.open_db(db)  # must not raise
    assert engine is not None
    assert toollog.record_turn(db, _rec("t")) is True
    toollog._engines.clear()


# --- read helpers --------------------------------------------------------------------------------


def test_read_helpers_return_empty_when_db_missing(tmp_path: Path) -> None:
    missing = tmp_path / "nope.db"
    assert recent_tools(missing) == []
    assert toollog.turns_for(missing, ["c1"]) == []
    assert toollog.messages_for(missing, "t1") == []
    assert toollog.turns_with_messages(missing, ["c1"]) == set()
    assert not missing.exists()


def test_turns_for_joins_tool_from_toollog(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    toollog.record_tool(
        db,
        toollog.ToolCall(
            tool_uuid="c1",
            tool="centaur_implement",
            created_at="2026-11-19T00:00:00+00:00",
            timer=toollog.TurnTimer(),
            status="ok",
            result={},
            attributes={},
        ),
    )
    toollog.record_turn(db, _rec("t1", tool_uuid="c1"))
    turns = toollog.turns_for(db, ["c1"])
    assert len(turns) == 1
    assert turns[0]["tool"] == "centaur_implement"


def test_messages_for_is_ordered_by_index(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    toollog.record_turn(
        db, _rec("t1"), messages=[_REQUEST_MESSAGE, _RESPONSE_MESSAGE], retention_days=14
    )
    rows = toollog.messages_for(db, "t1", retention_days=14)
    assert [r["message_index"] for r in rows] == [0, 1]


def test_turns_with_messages_returns_turn_uuid_set(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    toollog.record_turn(
        db, _rec("has-msgs", tool_uuid="c1"), messages=[_REQUEST_MESSAGE], retention_days=14
    )
    toollog.record_turn(db, _rec("no-msgs", tool_uuid="c1"), retention_days=14)
    result = toollog.turns_with_messages(db, ["c1"], retention_days=14)
    assert result == {"has-msgs"}


# --- metrics_from_usage: output-generation limit signals -----------------------------------------
#
# Two child-side signals ride the metrics ``warnings`` channel: a length-truncation signal (any of
# this run's responses had finish_reason='length') and a soft warning when the peak single-response
# output reaches OUTPUT_SOFT_LIMIT_FRACTION of the turn's per-request max_tokens.


def _usage(output_tokens: int = 10) -> Any:
    from pydantic_ai.usage import RunUsage

    return RunUsage(requests=2, input_tokens=100, output_tokens=output_tokens)


def _soft_warnings(metrics: dict[str, Any]) -> list[str]:
    return [w for w in metrics["warnings"] if "of max_tokens budget" in w]


def _truncation_warnings(metrics: dict[str, Any]) -> list[str]:
    return [w for w in metrics["warnings"] if "output truncated at max_tokens" in w]


def test_output_soft_limit_fraction_is_a_named_080_constant() -> None:
    assert toollog.OUTPUT_SOFT_LIMIT_FRACTION == 0.8


def test_metrics_from_usage_truncated_sets_output_truncated_and_a_loud_warning() -> None:
    m = toollog.metrics_from_usage(_usage(), truncated=True)
    assert m["output_truncated"] is True
    assert _truncation_warnings(m) == ["output truncated at max_tokens (finish_reason=length)"]
    # A distinct key: the request-count soft cap is a different axis and is never set here.
    assert "soft_limit_hit" not in m


def test_metrics_from_usage_not_truncated_records_neither_signal() -> None:
    m = toollog.metrics_from_usage(_usage(), truncated=False)
    assert not m.get("output_truncated")
    assert _truncation_warnings(m) == []
    assert m["warnings"] == []


def test_metrics_from_usage_default_call_records_no_output_signals() -> None:
    # Existing callers (no new kwargs) see the unchanged shape: no truncation, no soft warning.
    m = toollog.metrics_from_usage(_usage(output_tokens=999_999))
    assert not m.get("output_truncated")
    assert m["warnings"] == []


def test_metrics_from_usage_keeps_caller_warnings_alongside_the_truncation_warning() -> None:
    m = toollog.metrics_from_usage(_usage(), warnings=["URGENT"], truncated=True)
    assert "URGENT" in m["warnings"]
    assert len(_truncation_warnings(m)) == 1


@pytest.mark.parametrize(("peak", "pct"), [(800, 80), (820, 82), (1000, 100)])
def test_metrics_from_usage_peak_at_or_above_80pct_of_cap_warns(peak: int, pct: int) -> None:
    m = toollog.metrics_from_usage(_usage(), peak_output_tokens=peak, max_tokens=1000)
    soft = _soft_warnings(m)
    assert len(soft) == 1
    assert f"{pct}%" in soft[0]
    assert f"({peak}/1000)" in soft[0]
    # A WARNING only: it never sets the truncation boolean or the request-count key.
    assert not m.get("output_truncated")
    assert "soft_limit_hit" not in m


@pytest.mark.parametrize("peak", [0, 500, 799])
def test_metrics_from_usage_peak_below_80pct_of_cap_does_not_warn(peak: int) -> None:
    m = toollog.metrics_from_usage(_usage(), peak_output_tokens=peak, max_tokens=1000)
    assert _soft_warnings(m) == []
    assert m["warnings"] == []


@pytest.mark.parametrize("cap", [None, 0])
def test_metrics_from_usage_unknown_cap_skips_the_soft_warning(cap: int | None) -> None:
    # No fabricated denominator: an unknown (None/0) cap never warns, even for a huge peak.
    m = toollog.metrics_from_usage(
        _usage(output_tokens=500_000), peak_output_tokens=500_000, max_tokens=cap
    )
    assert _soft_warnings(m) == []
    assert m["warnings"] == []


def test_metrics_from_usage_unknown_peak_with_known_cap_does_not_crash() -> None:
    m = toollog.metrics_from_usage(_usage(), peak_output_tokens=None, max_tokens=1000)
    assert isinstance(m["warnings"], list)


def test_metrics_from_usage_truncated_and_near_cap_records_both_signals() -> None:
    m = toollog.metrics_from_usage(
        _usage(), truncated=True, peak_output_tokens=1000, max_tokens=1000
    )
    assert m["output_truncated"] is True
    assert len(_truncation_warnings(m)) == 1
    assert len(_soft_warnings(m)) == 1


def test_new_turn_record_carries_output_signals_into_attributes_not_soft_limit_hit() -> None:
    metrics = toollog.metrics_from_usage(
        _usage(), truncated=True, peak_output_tokens=900, max_tokens=1000
    )
    rec = toollog.new_turn_record(status="ok", metrics=metrics)
    # The boolean is a queryable attribute (json_extract), not a concrete column.
    assert rec.attributes["output_truncated"] is True
    assert any("output truncated at max_tokens" in w for w in rec.attributes["warnings"])
    assert any("of max_tokens budget" in w for w in rec.attributes["warnings"])
    # Populated warnings never set the request-count soft cap key.
    assert "soft_limit_hit" not in rec.attributes
    from dataclasses import fields

    assert "output_truncated" not in {f.name for f in fields(toollog.TurnRecord)}


def test_record_turn_persists_output_truncated_queryable_via_json_extract(tmp_path: Path) -> None:
    from sqlalchemy import text

    db = tmp_path / "toollog.db"
    metrics = toollog.metrics_from_usage(_usage(), truncated=True)
    rec = toollog.new_turn_record(status="ok", metrics=metrics)
    assert toollog.record_turn(db, rec) is True
    engine = toollog.open_db(db)
    with engine.connect() as conn:
        value = conn.execute(
            text("SELECT json_extract(attributes, '$.output_truncated') FROM turnlog")
        ).scalar_one()
    assert value == 1


# --- sandbox_attributes (unchanged) ------------------------------------------------------------


def test_sandbox_attributes_records_reachable_set_and_loopback() -> None:
    from centaur.config import ResolvedSandboxPolicy

    policy = ResolvedSandboxPolicy(egress_allow=("pypi.org",), loopback_ports=(0, 6379))
    attrs = toollog.sandbox_attributes(policy, derived_hosts=("gw.example", "dx.example"))
    assert attrs == {
        "allow_all_egress": False,
        "allowed_hosts": ["gw.example", "dx.example", "pypi.org"],
        "loopback_ports": [0, 6379],
        "deps_root": None,
        "java_home": None,
        "maven_settings": False,
        "host_config_reused": [],
        "host_os": None,
        "host_providers": [],
    }


def test_sandbox_attributes_names_the_host_profile() -> None:
    from centaur.config import ResolvedSandboxPolicy
    from centaur.sandbox.host import HostProfile

    host = HostProfile(os_name="debian", providers=("debian", "homebrew"))
    attrs = toollog.sandbox_attributes(ResolvedSandboxPolicy(), host=host)
    assert attrs is not None
    assert attrs["host_os"] == "debian"
    assert attrs["host_providers"] == ["debian", "homebrew"]


def test_sandbox_attributes_marks_open_egress_without_a_host_list() -> None:
    from centaur.config import ResolvedSandboxPolicy

    attrs = toollog.sandbox_attributes(
        ResolvedSandboxPolicy(allow_all_egress=True), derived_hosts=("gw",)
    )
    assert attrs is not None
    assert attrs["allow_all_egress"] is True
    # Open egress is recorded as such (never a silent allow-all); no concrete host list is implied.
    assert attrs["allowed_hosts"] is None


def test_sandbox_attributes_is_none_for_missing_policy() -> None:
    assert toollog.sandbox_attributes(None) is None


def test_sandbox_attributes_build_env_defaults() -> None:
    from centaur.config import ResolvedSandboxPolicy

    attrs = toollog.sandbox_attributes(ResolvedSandboxPolicy(), derived_hosts=("gw",))
    assert attrs is not None
    assert attrs["deps_root"] is None
    assert attrs["java_home"] is None
    assert attrs["maven_settings"] is False
    assert attrs["host_config_reused"] == []


def test_sandbox_attributes_records_build_env_paths_and_reused_ecosystems(tmp_path: Path) -> None:
    from centaur.config import ResolvedSandboxPolicy

    deps = tmp_path / "__deps__"
    jdk = tmp_path / "jdk"
    attrs = toollog.sandbox_attributes(
        ResolvedSandboxPolicy(),
        derived_hosts=("gw",),
        deps_root=deps,
        java_home=jdk,
        maven_settings=True,
        host_config_reused=("maven", "npm"),
    )
    assert attrs is not None
    assert attrs["deps_root"] == str(deps)
    assert attrs["java_home"] == str(jdk)
    assert attrs["maven_settings"] is True
    # Ecosystem NAMES only — never file contents.
    assert attrs["host_config_reused"] == ["maven", "npm"]
    # The blob stays JSON-serializable for the attributes column.
    json.dumps(attrs)


def test_centaur_version_is_the_installed_package_version() -> None:
    import importlib.metadata

    assert toollog.CENTAUR_VERSION == importlib.metadata.version("centaur-factory")


# --- record_turn_safe: the one best-effort turn writer every workflow uses -----------------------


async def _safe_in_call(db: Path, **kw: Any) -> list[dict[str, Any]]:
    async with toollog.tool_call(db, "centaur_x") as call:
        toollog.record_turn_safe(db, **kw)
    return toollog.turns_for(db, [call.tool_uuid])


@pytest.mark.parametrize("lazy", [False, True], ids=["values", "callables"])
async def test_record_turn_safe_persists_turn_and_messages(tmp_path: Path, lazy: bool) -> None:
    db = tmp_path / "toollog.db"
    attrs = {"stage": "verify", "task_id": "task-1"}
    sandbox = {"profile": "implement", "allow_all_egress": False}
    metrics = {"requests": 3, "input_tokens": 9, "messages": [_REQUEST_MESSAGE, _RESPONSE_MESSAGE]}
    turns = await _safe_in_call(
        db,
        status="ok",
        model="claude-x",
        duration_ms=1234,
        attributes=(lambda: dict(attrs)) if lazy else attrs,
        metrics=metrics,
        sandbox=(lambda: dict(sandbox)) if lazy else sandbox,
        retention_days=14,
    )
    assert len(turns) == 1
    turn = turns[0]
    assert turn["status"] == "ok"
    assert turn["model"] == "claude-x"
    assert turn["duration_ms"] == 1234
    assert turn["requests"] == 3
    assert turn["input_tokens"] == 9
    assert turn["attributes"]["stage"] == "verify"
    assert turn["attributes"]["task_id"] == "task-1"
    assert "messages" not in turn["attributes"]
    assert turn["sandbox"] == sandbox
    msgs = toollog.messages_for(db, turn["turn_uuid"], retention_days=14)
    assert [m["kind"] for m in msgs] == ["request", "response"]


async def test_default_retention_records_tool_and_turn_but_no_messages(tmp_path: Path) -> None:
    # Transcripts are opt-in: with no retention given, the toollog and turnlog rows are written
    # and the turn's messages are not.
    from sqlalchemy import func, select

    db = tmp_path / "toollog.db"
    turns = await _safe_in_call(
        db,
        status="ok",
        model="m",
        duration_ms=1,
        attributes={"stage": "verify"},
        metrics={"messages": [_REQUEST_MESSAGE, _RESPONSE_MESSAGE]},
    )
    toollog.record_turn(db, _rec("direct"), messages=[_REQUEST_MESSAGE, _RESPONSE_MESSAGE])
    assert len(turns) == 1
    engine = toollog.open_db(db)
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(toollog.toollog)).scalar() == 1
        assert conn.execute(select(func.count()).select_from(toollog.turnlog)).scalar() == 2
        assert conn.execute(select(func.count()).select_from(toollog.messagelog)).scalar() == 0


async def test_record_turn_safe_honours_retention_zero(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    turns = await _safe_in_call(
        db,
        status="ok",
        model="m",
        duration_ms=1,
        attributes={"stage": "judge"},
        metrics={"messages": [_REQUEST_MESSAGE, _RESPONSE_MESSAGE]},
        retention_days=0,
    )
    assert len(turns) == 1  # the turn row is still written ...
    assert (
        toollog.messages_for(db, turns[0]["turn_uuid"], retention_days=0) == []
    )  # ... no messages


async def test_record_turn_safe_without_metrics_or_sandbox(tmp_path: Path) -> None:
    db = tmp_path / "toollog.db"
    turns = await _safe_in_call(
        db, status="error", model=None, duration_ms=None, attributes={"stage": "assess"}
    )
    assert len(turns) == 1
    assert turns[0]["status"] == "error"
    assert turns[0]["sandbox"] is None
    assert toollog.messages_for(db, turns[0]["turn_uuid"]) == []


@pytest.mark.parametrize("which", ["attributes", "sandbox"])
async def test_record_turn_safe_swallows_a_raising_builder(tmp_path: Path, which: str) -> None:
    db = tmp_path / "toollog.db"

    def boom() -> dict[str, Any]:
        raise RuntimeError("assembly broke")

    kw: dict[str, Any] = {"attributes": {"stage": "x"}, "sandbox": None}
    kw[which] = boom
    turns = await _safe_in_call(db, status="ok", model="m", duration_ms=1, **kw)  # never raises
    assert turns == []  # the assembly failed, so nothing was recorded


async def test_record_turn_safe_swallows_a_db_failure(tmp_path: Path) -> None:
    bad = tmp_path / "dir_as_db"
    bad.mkdir()
    toollog.record_turn_safe(
        bad, status="ok", model="m", duration_ms=1, attributes={"stage": "x"}
    )  # never raises


async def test_record_turn_safe_swallows_a_raising_record_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> bool:
        raise RuntimeError("write broke")

    monkeypatch.setattr(toollog, "record_turn", boom)
    toollog.record_turn_safe(
        tmp_path / "toollog.db", status="ok", model="m", duration_ms=1, attributes={}
    )  # never raises


async def test_record_turn_safe_swallows_bad_metrics(tmp_path: Path) -> None:
    toollog.record_turn_safe(
        tmp_path / "toollog.db",
        status="ok",
        model="m",
        duration_ms=1,
        attributes={},
        metrics={"messages": object()},  # not iterable: messages_to_rows may raise
    )  # never raises


@pytest.mark.parametrize(("ready", "expected"), [(False, False), (True, True), (None, "absent")])
async def test_record_turn_safe_ready_kwarg(
    tmp_path: Path, ready: bool | None, expected: Any
) -> None:
    db = tmp_path / "toollog.db"
    turns = await _safe_in_call(
        db, status="ok", model="m", duration_ms=1, attributes={"stage": "assess"}, ready=ready
    )
    attrs = turns[0]["attributes"]
    if expected == "absent":
        assert "ready" not in attrs
    else:
        assert attrs["ready"] is expected


def test_new_turn_record_still_drops_falsey_attributes() -> None:
    # ready=False survives only via record_turn_safe's post-build set; the constructor is unchanged.
    rec = toollog.new_turn_record(status="ok", attributes={"ready": False, "stage": "assess"})
    assert "ready" not in rec.attributes
    assert rec.attributes["stage"] == "assess"


def test_new_turn_record_lifts_model_retry_metrics_into_attributes() -> None:
    # The child records transient-retry activity in metrics.json; new_turn_record moves it into the
    # turn's attributes (not a concrete column) for every workflow.
    metrics = {"requests": 2, "model_attempts": 3, "model_retry_last_error": "ModelHTTPError"}
    rec = toollog.new_turn_record(status="ok", metrics=metrics)
    assert rec.attributes["model_attempts"] == 3
    assert rec.attributes["model_retry_last_error"] == "ModelHTTPError"
    assert rec.requests == 2


def test_new_turn_record_lifts_the_max_event_wait_into_attributes() -> None:
    metrics = {"requests": 2, "model_attempts": 1, "model_max_event_wait_seconds": 3.712}
    rec = toollog.new_turn_record(status="ok", metrics=metrics)
    assert rec.attributes["model_max_event_wait_seconds"] == 3.712
    assert rec.attributes["model_attempts"] == 1


def test_new_turn_record_without_retry_metrics_adds_no_retry_attributes() -> None:
    rec = toollog.new_turn_record(status="ok", metrics={"requests": 1})
    assert "model_attempts" not in rec.attributes
    assert "model_retry_last_error" not in rec.attributes


def test_new_turn_record_carries_a_child_soft_limit_hit_into_attributes() -> None:
    # The child's _write_metrics sets soft_limit_hit from the run's request count; the parent
    # copies it into the turn record's attributes like any other metric attribute.
    metrics = {**toollog.metrics_from_usage(_usage()), "soft_limit_hit": True}
    rec = toollog.new_turn_record(status="ok", metrics=metrics)
    assert rec.attributes["soft_limit_hit"] is True
