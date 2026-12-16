"""The work-state PROJECTION: current state computed on read from the toollog event log.

There is deliberately **no ``stage`` field** anywhere. The factory pipeline is not a DAG — tools run
multiple times and out of order (``implement -> verify -> re-implement -> verify``), so any scalar
stage would be lossy or wrong. Instead, :func:`project_work_state` folds a task's ``toollog``
rows (the durable event log, read via the indexed ``manifest_id`` column) plus the ``state.db`` plan
approval and the manifest's ``abandoned_at`` into a :class:`WorkState`:

* **in-flight** — any ``pending`` toollog row (names the running tool); a hard crash leaves one.
* **planned** — the ``state.db`` ``plan`` row for the task is approved.
* **implemented** — the latest ``ok`` ``centaur_implement`` row (+ its timestamp).
* **verify verdict** — the latest ``ok`` ``centaur_verify`` row's ``result.verdict`` (advisory).
* **landed** — the latest ``ok`` ``centaur_land`` row's ``result`` (``pull_request_url`` /
  ``pushed_sha``), so those DERIVED facts come from the event log, never a stored manifest column.
* **last error** — the latest ``error`` row (+ its ``attributes.error``).
* **abandoned** — the manifest row's ``abandoned_at`` (a terminal ``state.db`` fact written by
  ``centaur_manifest_abandon``; toollog rows play no part in it).

Safe despite non-fatal toollog writes: **git is ground truth for the artifacts**, so the event log
is the authority only for the NARRATIVE, not the work. A lost implement write makes the projection
read "not implemented" while the committed change is still in git — the worst case is a redundant
re-run,
never data loss. Correctness-critical callers confirm against git themselves.

:func:`project_work_state` is pure over the rows and flags the caller passes in, so it is cheap and
unit-testable; :func:`project_for_task` does the reads (toollog rows, plan row, manifest row).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from centaur import state, toollog
from centaur.config import Settings

# The pipeline tools whose ``pending`` row means "work is in flight on the session". The manifest
# query tools (create/get/list/abandon) and reflect also write ``pending`` rows, but a pending
# ``manifest_get`` (which reads the log, so sees its OWN pending row) is NOT in-flight WORK — only a
# session-mutating pipeline tool caught mid-run is. plan is in: a crashed draft is in flight.
_IN_FLIGHT_TOOLS = frozenset(
    {"centaur_plan", "centaur_implement", "centaur_verify", "centaur_land"}
)


class WorkState(BaseModel):
    """The computed state of one task: a projection over the toollog event log + git + plan.

    Every field is DERIVED on read; none is a stored scalar. ``in_flight_tool`` names a running (or
    crashed-while-running) tool; ``pull_request_url``/``pushed_sha`` come from the latest land row's
    result; ``last_error`` from the latest error row.
    """

    model_config = ConfigDict(extra="ignore")

    task_id: str
    # A one-word summary for display/filtering (see :data:`_STATE_ORDER`): the most advanced state
    # reached, with in_flight / abandoned / error taking precedence.
    state: str
    in_flight: bool = False
    in_flight_tool: str = ""
    planned: bool = False
    implemented: bool = False
    implemented_at: str = ""
    verify_verdict: str = ""
    landed: bool = False
    pull_request_url: str = ""
    pushed_sha: str = ""
    abandoned: bool = False
    last_error: str = ""
    last_error_tool: str = ""


# State-filter vocabulary (what ``manifest_list(state_filter=...)`` accepts), most-advanced last.
_STATE_ORDER = (
    "new",
    "planned",
    "implemented",
    "verified",
    "landed",
)


def _attrs(row: dict[str, Any]) -> dict[str, Any]:
    attrs = row.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _result(row: dict[str, Any]) -> dict[str, Any]:
    result = row.get("result")
    return result if isinstance(result, dict) else {}


def _latest_ok(rows: list[dict[str, Any]], tool: str) -> dict[str, Any] | None:
    """The latest ``ok`` row for ``tool`` (rows are oldest-first, so the last match wins)."""
    match: dict[str, Any] | None = None
    for row in rows:
        if row.get("tool") == tool and row.get("status") == "ok":
            match = row
    return match


def project_work_state(
    task_id: str,
    rows: list[dict[str, Any]],
    *,
    plan_approved: bool,
    abandoned: bool,
) -> WorkState:
    """Fold a task's toollog ``rows`` (oldest first) + plan approval into a :class:`WorkState`.

    ``rows`` are the ``toollog`` rows for the task (``tool_rows_for_manifest``).
    ``plan_approved`` is whether the ``state.db`` plan row is approved and ``abandoned`` whether the
    manifest row is abandoned (the caller reads both; kept out of here so the projection stays
    pure). The derived ``state`` summary is the most advanced
    reached, overridden by ``abandoned`` / ``in_flight`` / ``error`` where they apply.
    """
    pending = [
        r for r in rows if r.get("status") == "pending" and r.get("tool") in _IN_FLIGHT_TOOLS
    ]
    in_flight_tool = str(pending[-1].get("tool") or "") if pending else ""

    implement_ok = _latest_ok(rows, "centaur_implement")
    verify_ok = _latest_ok(rows, "centaur_verify")
    land_ok = _latest_ok(rows, "centaur_land")

    errors = [r for r in rows if r.get("status") == "error"]
    last_error_row = errors[-1] if errors else None

    land_result = _result(land_ok) if land_ok is not None else {}

    state = WorkState(
        task_id=task_id,
        state="new",
        in_flight=bool(pending),
        in_flight_tool=in_flight_tool,
        planned=plan_approved,
        implemented=implement_ok is not None,
        implemented_at=str(implement_ok.get("created_at") or "") if implement_ok else "",
        verify_verdict=str(_result(verify_ok).get("verdict") or "") if verify_ok else "",
        landed=land_ok is not None,
        pull_request_url=str(land_result.get("pull_request_url") or ""),
        pushed_sha=str(land_result.get("pushed_sha") or ""),
        abandoned=abandoned,
        last_error=str(_attrs(last_error_row).get("error") or "") if last_error_row else "",
        last_error_tool=str(last_error_row.get("tool") or "") if last_error_row else "",
    )
    state.state = _summary_state(state)
    return state


def _summary_state(state: WorkState) -> str:
    """The one-word ``state`` summary; precedence: abandoned, then in_flight, then the ladder."""
    if state.abandoned:
        return "abandoned"
    if state.in_flight:
        return f"in_flight:{state.in_flight_tool}" if state.in_flight_tool else "in_flight"
    if state.landed:
        return "landed"
    if state.verify_verdict:
        return "verified"
    if state.implemented:
        return "implemented"
    if state.planned:
        return "planned"
    return "new"


def matches_state_filter(state: WorkState, state_filter: str) -> bool:
    """Whether ``state`` matches ``state_filter`` (``manifest_list``'s computed-state filter).

    An empty filter matches everything. ``in_flight`` / ``abandoned`` match on their flags; else the
    filter matches the ladder rung named (the summary ``state`` prefix before any ``:tool``).
    """
    wanted = state_filter.strip().lower()
    if not wanted:
        return True
    if wanted == "in_flight":
        return state.in_flight
    if wanted == "abandoned":
        return state.abandoned
    summary = state.state.split(":", 1)[0]
    return summary == wanted


def plan_is_approved(state_db: Path, task_id: str) -> bool:
    """Whether the ``state.db`` plan row for ``task_id`` is approved (False if absent).

    Best-effort: reads the ``plan`` row keyed by the task id.
    """
    stored = state.get_plan(state_db, task_id)
    return stored is not None and stored.approved


def project_for_task(settings: Settings, task_id: str) -> WorkState:
    """Compute the work-state projection for ``task_id`` (toollog + plan approval + abandoned).

    The one place that folds the durable ``toollog`` event log (via the indexed ``manifest_id``
    read), the ``state.db`` plan approval and the manifest's ``abandoned_at`` into a
    :class:`WorkState`. Shared by every consumer of
    the projection — the manifest query tools (:mod:`centaur.tools.manifest`) — so the single
    work-state source is computed one way,
    never duplicated. Pure-ish: the only I/O is the cheap DB reads; the fold itself is
    :func:`project_work_state`.
    """
    rows = toollog.tool_rows_for_manifest(
        settings.toollog_db,
        task_id,
        retention_days=settings.toollog.message_retention_days,
    )
    row = state.get_manifest(settings.state_db, task_id)
    return project_work_state(
        task_id,
        rows,
        plan_approved=plan_is_approved(settings.state_db, task_id),
        abandoned=row is not None and row.abandoned,
    )
