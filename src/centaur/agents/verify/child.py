"""Child entrypoint for one sandboxed verify turn.

Run as ``python -m centaur.agents.verify.child`` *inside* the nono sandbox. It reads its job from
``$CENTAUR_TURN_INPUT`` (the rubric, the project's check commands, and the session's pinned
``base_sha``), builds the verify agent over the WRITABLE checkout at ``$CENTAUR_TARGET_WORKTREE``,
runs the checks + judges, and writes a :class:`~centaur.agents.verify.types.VerifyResult` to
``$CENTAUR_TURN_RESULT``.

Shares the implement/planner child helpers (progress, pinned sections, metrics). The
SYSTEM prompt pins ``<sandbox>``, ``<task>`` (with ``base_sha``), the authoritative
``<requirements>`` (payload ``requirements``, when a requirements row exists) and ``<repo_guide>``;
the user prompt is ``<instructions>`` (the AC-N rubric + echo contract) plus ``<steering>``
(focus hints).
Git credentials never reach here; verify inspects the change with local git against ``base_sha``
(the checkout is an isolated clone), reads and runs, but never mutates tracked content or pushes.
"""

from __future__ import annotations

from typing import Any

from centaur.agents._child import (
    ChildTurn,
    load_job,
    run_child_main,
    run_child_turn,
)
from centaur.agents.implement.child import (
    _common_kwargs,
    _pinned_sections,
    _shell_env,
    _worktree,
)
from centaur.agents.model import ModelTurnConfig, turn_max_tokens
from centaur.agents.prompting import user_prompt
from centaur.agents.verify.agent import build_verifier


def _verify_prompt(job: dict[str, Any]) -> str:
    """``<instructions>`` (rubric with the AC-N echo contract + git commands) + ``<steering>``.

    The rubric stays in the task, built from the typed ``criteria``, so the per-AC echo contract the
    parent's reconcile relies on is unchanged; the full requirements are pinned in the system.
    """
    criteria = job.get("criteria") or []
    if criteria:
        rubric = (
            "ACCEPTANCE CRITERIA to verify against (echo each with its name and description, and "
            "give exactly one criteria_met entry per AC-N):\n"
            + "\n".join(f"- {c['name']}: {c['description']}" for c in criteria)
        )
    else:
        rubric = (
            "No acceptance criteria were supplied; give a general-quality judgment and leave "
            "criteria empty."
        )
    base = job.get("base_sha", "")
    hints = str(job.get("context") or "")
    return user_prompt(
        "Verify this change: run the project's checks, then judge against the rubric.\n\n"
        f"{rubric}\n\n"
        f"Work out the change with git: `git status --porcelain`, `git diff {base}`, and "
        f"`git log {base}..HEAD` for anything committed.",
        steering=[f"Focus hints from the caller:\n{hints}" if hints.strip() else ""],
    )


def _build_turn(job: dict[str, Any], tracing: Any) -> ChildTurn:
    common = _common_kwargs(job)
    agent = build_verifier(
        worktree=_worktree(),
        shell_env=_shell_env(job),
        pinned=_pinned_sections(job, plan=False, repo_guide=True),
        instrument=tracing.instrument,
        **common,
    )
    return ChildTurn(
        agent=agent,
        prompt=_verify_prompt(job),
        request_limit=common["request_limit"],
        soft_request_limit=common["soft_request_limit"],
        max_tokens=turn_max_tokens(ModelTurnConfig.model_validate(job["model"])),
    )


async def _run() -> int:
    job = load_job()
    return await run_child_turn(
        run_name=f"centaur_verify {job.get('task_id', '')}".strip(),
        start_stage="verify",
        start_note=f"Verify for {job.get('task_id', '')}.",
        done_note="Verify returned structured output.",
        build=_build_turn,
        job=job,
    )


def main() -> int:
    return run_child_main(_run, "verify")


if __name__ == "__main__":
    raise SystemExit(main())
