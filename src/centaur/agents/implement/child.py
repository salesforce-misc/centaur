"""Child entrypoint for one sandboxed implement-related turn.

Run as ``python -m centaur.agents.implement.child`` *inside* the nono sandbox. It reads its job from
``$CENTAUR_TURN_INPUT`` (a ``stage`` plus the model descriptor and stage inputs; the model
endpoint + key come from ``CENTAUR_MODEL_*`` env), builds that stage's
agent, runs it, and writes the structured result to ``$CENTAUR_TURN_RESULT``.

Stages, keyed by the agent role name (the plan is already typed, so there is no compose stage):
* ``discoverer``   — ready the worktree -> :class:`RepoGuide`. Two sub-modes keyed on the job's
  ``warmup_only`` flag: a FULL discover+warm (map the repo's build/test entry points AND warm the
  env), or a WARMUP-ONLY turn (a cached guide is injected; only warm the cold worktree + echo it).
* ``test_author``  — write the FAILING tests (TDD) -> :class:`WriteTestsResult`.
* ``implementer``  — write the change + run tests -> :class:`ImplementResult`.
* ``reviewer``     — judge the change (worked out with git against ``base_sha``) against the plan
  -> :class:`ReviewResult`.

The writable checkout is at ``$CENTAUR_TARGET_WORKTREE`` (mounted read-write by the parent for the
coder stages). Git credentials never reach here; the parent commits locally (``centaur_land`` is the
only tool that pushes / opens the PR).

Prompt placement (see :mod:`centaur.agents.prompting`): each stage's run-stable context is pinned
in the SYSTEM prompt — ``<sandbox>`` (the parent-rendered protocol), ``<task>`` (with the base
sha), ``<requirements>``, the approved ``<plan>`` markdown (test_author / implementer / reviewer)
and the ``<repo_guide>`` (warmup / test_author / implementer) — and the user prompt is only
``<instructions>`` plus volatile ``<steering>`` (test command, review feedback, caller context, the
tests-authored note, the implementer summary).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from centaur.agents._child import (
    ChildTurn,
    budget_kwargs,
    load_job,
    run_child_main,
    run_child_turn,
)
from centaur.agents.context_repos import context_roots
from centaur.agents.implement.agent import (
    build_discoverer,
    build_implementer,
    build_reviewer,
    build_test_author,
    build_warmer,
)
from centaur.agents.model import ModelTurnConfig, model_from_env, turn_max_tokens
from centaur.agents.prompting import (
    context_repos_section,
    pinned,
    plan_section,
    repo_guide_section,
    requirements_section,
    sandbox_section,
    task_section,
    user_prompt,
)


def _common_kwargs(job: dict[str, Any]) -> dict[str, Any]:
    """The model + the payload budget (read strictly) every coder stage's builder takes."""
    llm, settings = model_from_env(job)
    return dict(model=llm, settings=settings, **budget_kwargs(job))


def _worktree() -> Path:
    return Path(os.environ["CENTAUR_TARGET_WORKTREE"])


def _shell_env(job: dict[str, Any]) -> dict[str, str]:
    """The parent-resolved ``shell_safe`` env for the Coder's Shell (payload ``_shell_env`` key).

    Resolved once in the parent (``buildenv.resolve_shell_env``) and handed across the boundary, so
    the shell gets the SAME execution config (proxy routing, TMPDIR, CA, DEVELOPER_DIR) the sandbox
    set on the process — secret-free by construction. Empty when absent (older payload / non-coder).
    """
    raw = job.get("_shell_env") or {}
    return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}


def _repo_guide_text(job: dict[str, Any]) -> str:
    """Render the persisted repo guide (job ``repo_guide``) as terse prompt text, or a fallback."""
    guide = job.get("repo_guide")
    if not isinstance(guide, dict):
        return "(no repo guide; discover the project's checks and run the relevant ones)"
    lines: list[str] = []
    if guide.get("summary"):
        lines.append(str(guide["summary"]))
    for t in guide.get("targets") or []:
        if not isinstance(t, dict):
            continue
        paths = ", ".join(t.get("paths") or []) or "whole repo"
        setup = "; ".join(t.get("setup") or [])
        line = (
            f"- [{t.get('kind', 'test')}] {t.get('name', '?')}: `{t.get('command', '')}` ({paths})"
        )
        if setup:
            line += f" — setup: {setup}"
        lines.append(line)
    if guide.get("conventions"):
        lines.append(f"Conventions: {guide['conventions']}")
    return "\n".join(lines) or "(repo guide empty; discover and run the relevant checks)"


def _pinned_sections(job: dict[str, Any], *, plan: bool, repo_guide: bool) -> list[str]:
    """The run-stable system sections for a stage, in the fixed order.

    Always: the parent-rendered ``<sandbox>`` protocol and the ``<task>`` identity (with the
    base sha when sent); the authoritative ``<requirements>`` when the payload carries them; the
    approved ``<plan>`` markdown and the ``<repo_guide>`` when the stage asks for them; the
    ``<context_repos>`` listing when the payload carries context-repo clones (the discoverer's).
    """
    return pinned(
        sandbox_section(job),
        task_section(
            task_id=str(job.get("task_id") or ""),
            target_repo=str(job.get("target_repo") or ""),
            base_sha=str(job.get("base_sha") or ""),
        ),
        requirements_section(str(job.get("requirements") or "")),
        plan_section(str(job.get("plan_markdown") or "")) if plan else "",
        repo_guide_section(_repo_guide_text(job)) if repo_guide else "",
        context_repos_section(job),
    )


def _test_command_line(job: dict[str, Any]) -> str:
    return f"Test command: {job.get('test_command') or '(none determined; use the repo guide)'}"


def _discover_prompt(job: dict[str, Any]) -> str:
    return user_prompt(
        f"Discover how to build, test, and check this repository ({job['target_repo']}), then "
        "return the repo guide.",
        steering=[
            "Change being planned (what the guide must help build + verify):\n"
            f"{job.get('plan_summary', '')}",
        ],
    )


def _warmup_prompt(job: dict[str, Any]) -> str:
    return user_prompt(
        f"Warm up this freshly checked-out repository ({job['target_repo']}) from the KNOWN repo "
        "guide pinned in the system prompt: run the primary target's setup commands, confirm the "
        "primary check starts (deps resolve), then return the same guide. Do not explore or "
        "re-derive it."
    )


def _write_tests_prompt(job: dict[str, Any]) -> str:
    feedback = job.get("review_feedback")
    return user_prompt(
        "Write the failing tests for the pinned plan, then confirm they fail.",
        steering=[
            _test_command_line(job),
            f"REVIEW FEEDBACK to reflect in the tests:\n{feedback}" if feedback else "",
        ],
    )


def _implement_prompt(job: dict[str, Any]) -> str:
    steering = [_test_command_line(job)]
    if job.get("tests_authored"):
        files = job.get("test_files") or []
        files_line = (", ".join(files)) if files else "(see `git status` against the base sha)"
        steering.append(
            "TESTS HAVE ALREADY BEEN WRITTEN for this change by another agent; make them pass by "
            f"changing the implementation, without weakening them. Test files: {files_line}"
        )
    if job.get("context"):
        steering.append(f"ADDITIONAL CONTEXT / STEERING from the caller:\n{job['context']}")
    if job.get("review_feedback"):
        steering.append(f"REVIEW FEEDBACK to address:\n{job['review_feedback']}")
    return user_prompt(
        "Implement the pinned plan in the repository, then run the relevant checks.",
        steering=steering,
    )


def _review_prompt(job: dict[str, Any]) -> str:
    """The review prompt: the git commands as the task; the implementer summary as steering.

    The reviewer works out the change itself in its isolated session clone; the base sha is pinned
    on the manifest (and in ``<task>``), so the review input is deterministic.
    """
    base = job.get("base_sha", "")
    tdd_note = (
        "TESTS WERE AUTHORED SEPARATELY for this change (before implementation). Verify the "
        "implementation satisfies them and that they were not weakened, skipped, or deleted "
        "to pass."
        if job.get("tests_authored")
        else ""
    )
    return user_prompt(
        "Review this change against the pinned plan and requirements: judge it against every "
        "acceptance criterion (AC-N). Work out the change with git: `git status --porcelain`, "
        f"`git diff --stat {base}`, `git diff {base} -- <path>`, and `git log {base}..HEAD` for "
        "anything committed. Review every changed and untracked file.",
        steering=[f"Implementer summary:\n{job.get('implement_summary', '')}", tdd_note],
    )


def _build_turn(job: dict[str, Any], tracing: Any) -> ChildTurn:
    """Select this stage's builder + prompt (coder stages share the writable grounding)."""
    stage = job["stage"]
    common = _common_kwargs(job)
    agent: Any
    if stage == "reviewer":
        agent = build_reviewer(
            instrument=tracing.instrument,
            worktree=_worktree(),
            shell_env=_shell_env(job),
            pinned=_pinned_sections(job, plan=True, repo_guide=False),
            **common,
        )
        prompt = _review_prompt(job)
    else:
        builder: Callable[..., Any]
        extra: dict[str, Any] = {}
        if stage == "discoverer" and job.get("warmup_only"):
            # Cache hit: a repo guide is injected; only warm the cold worktree and echo it back.
            builder, plan, guide, prompt = build_warmer, False, True, _warmup_prompt(job)
        elif stage == "discoverer":
            builder, plan, guide, prompt = build_discoverer, False, False, _discover_prompt(job)
            extra = {"context_roots": context_roots(job)}
        elif stage == "test_author":
            builder, plan, guide, prompt = build_test_author, True, True, _write_tests_prompt(job)
        elif stage == "implementer":
            builder, plan, guide, prompt = build_implementer, True, True, _implement_prompt(job)
        else:  # pragma: no cover - the parent only ever sends the known stages
            raise ValueError(f"unknown implement stage: {stage!r}")
        agent = builder(
            worktree=_worktree(),
            shell_env=_shell_env(job),
            pinned=_pinned_sections(job, plan=plan, repo_guide=guide),
            instrument=tracing.instrument,
            **extra,
            **common,
        )
    return ChildTurn(
        agent=agent,
        prompt=prompt,
        request_limit=common["request_limit"],
        soft_request_limit=common["soft_request_limit"],
        max_tokens=turn_max_tokens(ModelTurnConfig.model_validate(job["model"])),
    )


async def _run() -> int:
    job = load_job()
    stage = job["stage"]
    return await run_child_turn(
        run_name=f"centaur_implement {stage} {job.get('task_id', '')}".strip(),
        start_stage=stage,
        start_note=f"{stage.capitalize()} for {job.get('task_id', '')}.",
        done_note=f"{stage.capitalize()} returned structured output.",
        build=_build_turn,
        job=job,
    )


def main() -> int:
    return run_child_main(_run, "implement")


if __name__ == "__main__":
    raise SystemExit(main())
