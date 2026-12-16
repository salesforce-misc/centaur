"""Child entrypoint for one sandboxed reflect judge turn.

Run as ``python -m centaur.agents.reflect.child`` *inside* the nono sandbox (tight ``plan`` profile,
no filesystem roots). It reads its job from ``$CENTAUR_TURN_INPUT`` (a parent-rendered
transcript + optional mismatch context), runs the tool-less judge, and writes a
:class:`~centaur.agents.reflect.types.JudgeResult` to ``$CENTAUR_TURN_RESULT`` (metrics to
``$CENTAUR_TURN_METRICS``). No git or DB I/O happens here.
"""

from __future__ import annotations

from typing import Any

from centaur.agents._child import (
    ChildTurn,
    budget_kwargs,
    load_job,
    run_child_main,
    run_child_turn,
)
from centaur.agents.model import ModelTurnConfig, model_from_env, turn_max_tokens
from centaur.agents.prompting import user_prompt
from centaur.agents.reflect.agent import build_judge


def _judge_prompt(job: dict[str, Any]) -> str:
    """``<instructions>`` (turn identity) + ``<steering>`` (rubric, mismatch) + ``<transcript>``.

    The payload's ``sandbox_protocol`` is deliberately NOT placed here: the judge is tool-less, so
    its system prompt carries the fixed tool-less sandbox note instead.
    """
    rubric = job.get("rubric")
    mismatch = job.get("mismatch_context")
    return user_prompt(
        "Judge this recorded turn.\n"
        f"turn_uuid: {job.get('turn_uuid', '')}\ntool: {job.get('tool', '')}\n"
        f"stage: {job.get('stage', '')}",
        steering=[
            f"RUBRIC:\n{rubric}" if rubric else "",
            f"MISMATCH CONTEXT:\n{mismatch}" if mismatch else "",
        ],
        transcript=str(job.get("transcript") or "(empty)"),
    )


def _build_turn(job: dict[str, Any], tracing: Any) -> ChildTurn:
    budget = budget_kwargs(job)
    llm, settings = model_from_env(job)
    agent = build_judge(
        pinned=(), model=llm, settings=settings, instrument=tracing.instrument, **budget
    )
    return ChildTurn(
        agent=agent,
        prompt=_judge_prompt(job),
        request_limit=budget["request_limit"],
        soft_request_limit=budget["soft_request_limit"],
        max_tokens=turn_max_tokens(ModelTurnConfig.model_validate(job["model"])),
    )


async def _run() -> int:
    job = load_job()
    return await run_child_turn(
        run_name=f"centaur_reflect {job.get('turn_uuid', '')}".strip(),
        start_stage="judge",
        start_note=f"Judging turn {job.get('turn_uuid', '')}.",
        done_note="Judge returned structured output.",
        build=_build_turn,
        job=job,
    )


def main() -> int:
    return run_child_main(_run, "reflect judge")


if __name__ == "__main__":
    raise SystemExit(main())
