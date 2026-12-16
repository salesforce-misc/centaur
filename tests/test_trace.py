"""Tests for the ``@trace`` decorator (``src/centaur/tools/_trace.py``).

``@trace`` wraps an async MCP tool so its parent ``toollog`` row is declared once: a ``pending`` row
at entry, resolved to ``ok``/``error`` at exit, with ``manifest_id`` + ``attributes`` derived from
the bound args and ``result`` read from the return value. It owns ONLY the parent toollog row (not
the turn path, not Phoenix) — the scope limit D9 draws.

The decorated tools under test are defined at MODULE level (as real tool modules are), so they live
in a module that defines ``load_settings`` — which ``@trace`` resolves from the wrapped function's
globals. ``load_settings`` here reads a per-test holder each test sets, mirroring how production
tests ``monkeypatch.setattr(some_tool, "load_settings", ...)``.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest

from _toollog_read import recent_tools
from centaur import toollog
from centaur.config import LLMConfig, ServerSettings, Settings
from centaur.tools import _trace
from centaur.tools._trace import resolve_load_settings, trace

# The settings the module-level ``load_settings`` returns; each test points it at a tmp state dir.
_CURRENT: Settings | None = None
# When set, ``load_settings`` raises it (to exercise the config-less path).
_LOAD_ERROR: Exception | None = None


def load_settings() -> Settings:
    """Module-level loader @trace resolves from these tools' globals (the real-module shape)."""
    if _LOAD_ERROR is not None:
        raise _LOAD_ERROR
    assert _CURRENT is not None
    return _CURRENT


def _settings(tmp_path: Path) -> Settings:
    server = ServerSettings(llm=LLMConfig(), state_dir=str(tmp_path / "state"))
    return Settings(path=tmp_path / "config.toml", server=server)


@pytest.fixture(autouse=True)
def _reset() -> Any:
    global _CURRENT, _LOAD_ERROR
    _CURRENT = None
    _LOAD_ERROR = None
    yield
    _CURRENT = None
    _LOAD_ERROR = None


# --- the tools under test (module-level, like real tool modules) ----------------------------------


@trace("centaur_demo", manifest_arg="task_id")
async def _basic(task_id: str) -> dict[str, object]:
    # While the body runs, a pending row already exists (the hard-crash signal).
    mid_run = recent_tools(load_settings().toollog_db)
    assert len(mid_run) == 1
    assert mid_run[0]["status"] == "pending"
    return {"task_id": task_id, "ok": True}


@trace("centaur_demo", manifest_arg="task_id")
async def _boom(task_id: str) -> dict[str, object]:
    raise RuntimeError("boom")


@trace(
    "centaur_demo",
    manifest_arg="task_id",
    attributes=lambda _s, a: {"repo_key": a.get("repo"), "extra": None},
)
async def _with_attributes(task_id: str, repo: str) -> dict[str, object]:
    return {}


@trace("centaur_demo", manifest_id=lambda _s, a: a.get("plan", "").split("/")[-1] or None)
async def _with_manifest_deriver(plan: str) -> dict[str, object]:
    return {}


@trace("centaur_demo", manifest_arg="task_id")
async def _body_sets_error(task_id: str) -> dict[str, object]:
    call = toollog.current_tool_call()
    assert call is not None
    call.status = "error"
    call.attributes["error"] = "not ready"
    return {"ready": False}


@trace("centaur_demo", manifest_arg="task_id")
async def _documented(task_id: str, context: str = "") -> dict[str, object]:
    """Demo docstring."""
    return {}


# --- tests ----------------------------------------------------------------------------------------


async def test_trace_records_pending_then_ok(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    result = await _basic(task_id="task-1")
    assert result == {"task_id": "task-1", "ok": True}

    rows = recent_tools(settings.toollog_db)
    assert len(rows) == 1  # pending upserted in place to ok (not a second row)
    row = rows[0]
    assert row["tool"] == "centaur_demo"
    assert row["status"] == "ok"
    assert row["manifest_id"] == "task-1"
    assert row["result"] == {"task_id": "task-1", "ok": True}
    assert row["duration_ms"] is not None


async def test_trace_derives_manifest_id_from_args(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    await _basic(task_id="task-77")
    rows = recent_tools(settings.toollog_db)
    assert rows[0]["manifest_id"] == "task-77"
    # The identity is mirrored onto the attributes blob too.
    assert rows[0]["attributes"]["task_id"] == "task-77"


async def test_trace_records_error_on_exception(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        await _boom(task_id="task-9")
    rows = recent_tools(settings.toollog_db)
    assert len(rows) == 1  # the pending row became the error row (no dangling pending)
    assert rows[0]["status"] == "error"
    assert rows[0]["manifest_id"] == "task-9"
    assert "boom" in rows[0]["attributes"]["error"]
    assert "RuntimeError" in rows[0]["attributes"]["error"]


async def test_trace_attributes_deriver_runs_at_entry(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    await _with_attributes(task_id="task-1", repo="acme__foo")
    rows = recent_tools(settings.toollog_db)
    assert rows[0]["attributes"]["repo_key"] == "acme__foo"
    # None attributes are dropped (record_pending/record_tool drop None), never stored as null keys.
    assert "extra" not in rows[0]["attributes"]


async def test_trace_manifest_id_deriver_overrides_arg(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    await _with_manifest_deriver(plan="plans/task-321")
    assert recent_tools(settings.toollog_db)[0]["manifest_id"] == "task-321"


async def test_trace_body_can_set_status_via_current_tool_call(tmp_path: Path) -> None:
    global _CURRENT
    _CURRENT = settings = _settings(tmp_path)
    result = await _body_sets_error(task_id="task-1")
    assert result == {"ready": False}  # a body-set status is NOT an exception: the tool returns
    rows = recent_tools(settings.toollog_db)
    assert rows[0]["status"] == "error"
    assert rows[0]["attributes"]["error"] == "not ready"


async def test_trace_runs_unrecorded_when_settings_cannot_load(tmp_path: Path) -> None:
    global _CURRENT, _LOAD_ERROR
    _CURRENT = settings = _settings(tmp_path)
    _LOAD_ERROR = RuntimeError("config exploded")
    # With no settings there is nowhere to record, so the tool runs UNRECORDED (returns normally).
    assert await _with_manifest_deriver(plan="plans/task-1") == {}
    assert recent_tools(settings.toollog_db) == []  # no DB written


async def test_trace_recording_failure_never_breaks_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global _CURRENT
    _CURRENT = _settings(tmp_path)

    def db_down(*_a: Any, **_k: Any) -> bool:
        raise RuntimeError("db down")

    monkeypatch.setattr(toollog, "record_tool", db_down)
    monkeypatch.setattr(toollog, "record_pending", db_down)
    # _basic asserts a pending row mid-run, so use the attribute tool (no such assert) here.
    assert await _with_attributes(task_id="task-1", repo="x") == {}  # telemetry failure swallowed


async def test_trace_preserves_name_and_signature() -> None:
    # functools.wraps keeps the identity FastMCP introspects for the tool schema.
    assert _documented.__name__ == "_documented"
    assert _documented.__doc__ == "Demo docstring."
    assert list(inspect.signature(_documented).parameters) == ["task_id", "context"]


def test_resolve_load_settings_prefers_the_wrapped_modules() -> None:
    # A function defined in THIS module resolves THIS module's load_settings (what the tools use).
    async def here() -> None: ...

    assert resolve_load_settings(here) is load_settings


def test_resolve_load_settings_falls_back_to_the_real_loader() -> None:
    import types

    from centaur.config import load_settings as canonical

    # A function whose module defines no load_settings falls back to the canonical one. Build a bare
    # function bound to an empty module namespace (no load_settings in scope).
    module = types.ModuleType("centaur.tools._trace_test_plain")
    code = (lambda: None).__code__  # noqa: E731 - just need a code object to rebind
    plain = types.FunctionType(code, module.__dict__, "plain")
    assert resolve_load_settings(plain) is canonical


def test_scope_limit_trace_does_not_touch_the_turn_path() -> None:
    # D9: @trace owns ONLY the parent toollog row — it never reaches into the turn path (turnlog /
    # messagelog, captured at the source) or Phoenix (child-side OTLP). Guard a future change from
    # conflating them by asserting the module's CODE references none of those surfaces. "Phoenix"
    # appears in the module docstring (explaining the exclusion), so check code identifiers only.
    tree = ast.parse(Path(_trace.__file__).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Name):
            names.add(node.id)
    for forbidden in ("record_turn", "new_turn_record", "turnlog", "messagelog"):
        assert forbidden not in names
