"""Test-only read helper for the ``toollog`` table.

Lives in the test tree, not in ``centaur.toollog``: the production code writes toollog rows but
never reads them back (reflect reads ``turnlog``/``messagelog``, not ``toollog``), so a "recent
tool rows" reader is test infrastructure. Tests import it as a sibling module (pytest's default
``prepend`` import mode puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select

from centaur.toollog import DEFAULT_MESSAGE_RETENTION_DAYS, open_db, toollog


def recent_tools(
    db_path: Path,
    *,
    tool: str | None = None,
    limit: int = 50,
    retention_days: int = DEFAULT_MESSAGE_RETENTION_DAYS,
) -> list[dict[str, Any]]:
    """The most recent ``toollog`` rows (newest first), optionally for one tool; ``[]`` if no DB."""
    if not db_path.exists():
        return []
    stmt = select(toollog).order_by(toollog.c.created_at.desc(), toollog.c.id.desc()).limit(limit)
    if tool is not None:
        stmt = stmt.where(toollog.c.tool == tool)
    engine = open_db(db_path, message_retention_days=retention_days)
    with engine.connect() as conn:
        return [dict(row) for row in conn.execute(stmt).mappings()]
