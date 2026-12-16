"""`centaur_reflect`: reflect on one ``(task_id, repo)`` episode recorded in toollog.db.

READ-ONLY: it takes no session lock and never touches a work session, a plan, or git state; it reads
the toollog/turnlog/messagelog tables (excluding its own calls) and, through the host's ``gh`` in
the parent, the PR land opened. A deterministic pass (economics, lineage incl. nono sandbox
denials, PR outcome) always runs and is the whole of ``fast=True`` (no model, no sandbox). The full
pass adds an LLM judge that replays each selected model turn in its own tightly sandboxed, tool-less
turn and returns findings tagged ``context | prompt | orchestration``. Registered ``task=True`` (the
full pass is costed).
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from centaur import plans
from centaur.config import Settings, load_settings
from centaur.tools._trace import trace
from centaur.workflows.reflect import ReflectDeps, ReflectInputs, run_reflect


def _attributes(_settings: Settings, args: dict[str, Any]) -> dict[str, object]:
    return {"target_repo": str(args.get("target_repo") or "").strip(), "fast": args.get("fast")}


@trace("centaur_reflect", manifest_arg="task_id", attributes=_attributes)
async def centaur_reflect(
    task_id: Annotated[
        str,
        Field(description=plans.TASK_ID_DESCRIPTION),
    ],
    target_repo: Annotated[
        str,
        Field(description="SSH git URL of the episode's repository. Required."),
    ],
    fast: Annotated[
        bool,
        Field(
            default=False,
            description=(
                "When true, run only the deterministic pass (economics, lineage, sandbox denials, "
                "PR outcome): no model and no sandbox. When false (default), also judge each "
                "recorded model turn with the [reflect] judge model; judging needs stored "
                "transcripts, i.e. [toollog] message_retention_days above 0."
            ),
        ),
    ] = False,
) -> dict[str, object]:
    """Reflect on one (task_id, repo) episode and return a serialized ReflectReport.

    ``@trace`` writes one ``centaur_reflect`` toollog row (its ``result`` is the report); each judge
    turn is a turnlog row under it.
    """
    task_id = plans.validate_task_id(task_id)
    if not target_repo.strip():
        raise ValueError("target_repo is required")
    settings = load_settings()
    report = await run_reflect(
        ReflectInputs(task_id=task_id, target_repo=target_repo.strip(), fast=fast),
        ReflectDeps(settings=settings),
    )
    return report.model_dump()
