"""Child entrypoint for one sandboxed planning turn.

Run as ``python -m centaur.agents.planner.child`` *inside* the nono sandbox. It reads its job from
``$CENTAUR_TURN_INPUT``, builds its pydantic-ai model from the payload descriptor plus the
``CENTAUR_MODEL_*`` env (:func:`~centaur.agents.model.model_from_env`; the provider is reachable
only through the proxy), and drafts or revises the plan.

Grounding is layered: the **target repo is checked out read-only** at ``$CENTAUR_TARGET_WORKTREE``
(mounted into the sandbox by the parent), and the planner reads it with the harness file tools +
``RepoContext`` (which autoloads the repo's own ``AGENTS.md``/``CLAUDE.md``). Optional read-only
context repos (shallow clones the parent mounts as extra read roots, listed in the payload's
``context_repos``) are read through the ``context_*`` tools and announced in a pinned
``<context_repos>`` section.

The agent returns
*structured* :class:`PlanContent`; the child does no writing. The structured content is written to
``$CENTAUR_TURN_RESULT`` and the unsandboxed parent renders the ADR deterministically and owns all
git. For a revise, the current plan body is passed in via the job.

Prompt placement (see :mod:`centaur.agents.prompting`): the run-stable context — the
parent-rendered sandbox protocol, the ``<task>`` identity and the authoritative
``<requirements>`` — is pinned in the SYSTEM prompt; the user prompt is only ``<instructions>`` plus
volatile ``<steering>`` (focus hints or reviewer feedback) and, for review/revise, the current plan
as markdown under ``<plan_under_review>``.

Progress lines are appended to ``$CENTAUR_TURN_PROGRESS`` so the parent can tail them while the
blocking ``sandboxed_exec`` runs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from centaur.agents._child import (
    ChildTurn,
    _load_message_history,
    budget_kwargs,
    load_job,
    run_child_main,
    run_child_turn,
)
from centaur.agents.context_repos import context_roots
from centaur.agents.model import ModelTurnConfig, model_from_env, turn_max_tokens
from centaur.agents.planner.agent import build_plan_reviewer, build_planner
from centaur.agents.prompting import (
    context_repos_section,
    pinned,
    requirements_section,
    sandbox_section,
    task_section,
    user_prompt,
)


def _build_agent(job: dict[str, Any], budget: dict[str, int], instrument: Any) -> Any:
    """Build the planner or the reviewer for this turn (they share grounding; differ by output)."""
    llm, settings = model_from_env(job)
    builder = build_plan_reviewer if job["mode"] == "review" else build_planner
    return builder(
        model=llm,
        settings=settings,
        target_worktree=Path(os.environ["CENTAUR_TARGET_WORKTREE"]),
        context_roots=context_roots(job),
        instrument=instrument,
        **budget,
        pinned=_pinned_sections(job),
    )


def _pinned_sections(job: dict[str, Any]) -> list[str]:
    """The run-stable system sections: sandbox protocol, task, requirements, context repos."""
    return pinned(
        sandbox_section(job),
        task_section(
            task_id=str(job.get("task_id") or ""),
            target_repo=str(job.get("target_repo") or ""),
            target_branch=str(job.get("target_branch") or ""),
        ),
        requirements_section(str(job.get("requirements") or "")),
        context_repos_section(job),
    )


def _prompt(job: dict[str, Any]) -> str:
    context = str(job.get("context") or "")
    current_plan = str(job.get("current_plan") or "")
    if job["mode"] == "review":
        return user_prompt(
            "Review the plan under review against the actual code and the pinned requirements. "
            "Confirm each acceptance criterion (AC-N) is addressed and there are no critical "
            "issues, answer the plan's open questions from the code where you can, and return "
            "your structured review. Approve when the plan is sound and complete; do not nitpick.",
            steering=[f"Focus hints from the requester:\n{context}" if context.strip() else ""],
            plan_under_review=current_plan,
        )
    if job["mode"] == "revise":
        return user_prompt(
            "Revise the plan under review using the feedback in <steering>. Keep what holds.\n\n"
            "The current plan is given as its rendered markdown view: the front matter carries "
            "`role`, `components` and `related`; the title heading is `title`; the Executive "
            "summary, Details, Open questions and Tests sections map to `executive_summary`, "
            "`details`, `open_questions` and `tests_required`/`test_plan`. Apply the feedback and "
            "return the full set of structured fields again. Edit each field in place: put open "
            "questions in `open_questions` and testing in `test_plan`, NOT as headings inside "
            "`details` (those sections are rendered from their own fields, so duplicating them "
            "produces two of each in the document). The feedback is instruction for you; do not "
            "paste its wording into any field.",
            steering=[f"Reviewer feedback:\n{context}" if context.strip() else ""],
            plan_under_review=current_plan,
        )
    return user_prompt(
        f"Write an implementation plan for task {job['task_id']} (identity and "
        "requirements are pinned in the system prompt).",
        steering=[f"Focus hints from the requester:\n{context}" if context.strip() else ""],
    )


def _build_turn(job: dict[str, Any], tracing: Any) -> ChildTurn:
    budget = budget_kwargs(job)
    return ChildTurn(
        agent=_build_agent(job, budget, tracing.instrument),
        prompt=_prompt(job),
        request_limit=budget["request_limit"],
        soft_request_limit=budget["soft_request_limit"],
        # Prior message history for THIS agent (planner or reviewer): the parent persists it
        # across loop iterations and hands it back so the agent resumes where it left off.
        history=_load_message_history(job.get("message_history")),
        max_tokens=turn_max_tokens(ModelTurnConfig.model_validate(job["model"])),
    )


async def _run() -> int:
    # Serializes the structured output (PlanContent for draft/revise, PlanReview for review) plus
    # the trace id and the updated message history of THIS agent (persisted for its next turn).
    job = load_job()
    mode = job["mode"]
    return await run_child_turn(
        run_name=f"centaur_plan {mode} {job['task_id']}",
        start_stage=mode,
        start_note=f"{mode.capitalize()} plan for {job['task_id']}.",
        done_note=f"{mode.capitalize()} returned structured output.",
        build=_build_turn,
        carry_history=True,
        job=job,
    )


def main() -> int:
    return run_child_main(_run, "planner")


if __name__ == "__main__":
    raise SystemExit(main())
