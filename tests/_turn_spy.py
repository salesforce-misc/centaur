"""Test-only spy on ``toollog.record_turn_safe``, the one best-effort turn writer.

Wraps the real helper (so rows are still written) and records each call's kwargs with any lazy
``attributes`` / ``sandbox`` builder resolved, so a workflow test can assert WHAT it handed the
helper without depending on whether it passed a value or a zero-arg callable. Tests import it as a
sibling module (pytest's default ``prepend`` import mode puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

from typing import Any

import pytest

from centaur import toollog


def _resolve(value: Any) -> Any:
    try:
        return value() if callable(value) else value
    except Exception:  # noqa: BLE001 - a raising builder is the helper's to swallow, not the spy's
        return None


def spy_record_turn_safe(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Patch ``toollog.record_turn_safe`` with a pass-through spy; return its (growing) call log."""
    real = toollog.record_turn_safe
    calls: list[dict[str, Any]] = []

    def _spy(*args: Any, **kwargs: Any) -> Any:
        seen = dict(kwargs)
        seen["attributes"] = _resolve(kwargs.get("attributes")) or {}
        seen["sandbox"] = _resolve(kwargs.get("sandbox"))
        calls.append(seen)
        return real(*args, **kwargs)

    monkeypatch.setattr(toollog, "record_turn_safe", _spy)
    return calls
