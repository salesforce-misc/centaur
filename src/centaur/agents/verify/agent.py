"""The verify agent, composed from pydantic-ai-harness capabilities.

Runs *inside* the nono sandbox (child process) over a WRITABLE checkout: unlike the implement
graph's read-only inner review, verify actually RUNS the repo's checks (the entry points the
discover stage found, carried in on the repo guide) and then judges the change. So it is a ``Coder``
turn (file tools + shell), not a diff-only reviewer. The session checkout is an isolated clone with
its own object store, so the verifier works out the change itself with git against the pinned
``base_sha`` (inspect only: it never commits, resets, or alters tracked content). Its verdict
carries the objective evidence it ran plus a judgment against an explicit rubric: the task's
acceptance criteria (named AC-N), plus optional focus hints from the caller.

The implement graph keeps its own cheaper read-only reviewer (``agents/implement``) for the fast
inner self-correction loop; this is the separate, executable, authoritative capability behind
``centaur_verify``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic_ai import Agent

from centaur.agents.implement.agent import _coder_agent
from centaur.agents.verify.types import VerifyResult

_VERIFY_ROLE = """\
You are a staff engineer VERIFYING a proposed change: you run the project's own checks and then
judge the result against an explicit rubric. You return a structured pass/fail verdict with
evidence."""

_VERIFY_INSTRUCTIONS = """\
The repo is WRITABLE in your workspace and you have a shell — USE IT to actually run the checks; do
not judge from the diff alone.

The RUBRIC (acceptance criteria named AC-1..AC-N) is listed in <instructions>, with the
authoritative requirements pinned below as the `requirements` section; focus hints ride in
<steering>, and the base sha the change is scoped against is in the `task` section. The workspace is
a real git checkout: work out the change with `git status --porcelain`, `git diff <base_sha>`
(working tree vs base), and `git log <base_sha>..HEAD` / `git diff <base_sha>...HEAD` (committed
work). You may inspect with git (`status`, `diff`, `log`, `show`, `blame`) and roll back a file a
check dirtied with `git restore <path>` or `git checkout -- <path>`. History is read-only to you:
commit, stash, reset and branch changes fail. Never alter tracked content or git config. The repo
guide (the build/test/CI entry points + conventions discovered earlier, each with the paths it
covers) is pinned below as the `repo_guide` section.

Do this:
1. Run the repo guide's check targets — prioritise the ones whose paths cover the changed files,
   plus any build/compile step they depend on (run each target's setup first). If the guide is
   empty, find the project's own test/lint/type commands from its guidance
   (AGENTS.md/README/Makefile) and run those. Capture whether each passed and a short output
   excerpt.
2. Judge the change against EACH rubric criterion: is it met? Point to the evidence (a diff location
   or a check result). If no rubric was supplied, say so and give a general-quality judgment instead
   of inventing criteria.
3. Decide the overall verdict: "pass" only if the checks pass AND the rubric is satisfied.

Return:
- verdict: "pass" or "fail".
- summary: a short paragraph on your overall assessment.
- criteria: the acceptance criteria you judged against, each echoed EXACTLY with its `name` (AC-N)
  and `description` (empty if none was supplied). Never invent, rename or renumber criteria.
- criteria_met: one entry per AC-N — criterion ({{name, description}}), met (bool), evidence.
- checks: each command you ran — command, passed (bool), output_excerpt (truncated).
- findings: for a fail, each with observation, suggestion, location. Empty when it passes.

Do NOT implement the change or fix failures — you only verify and report. If a criterion cannot be
verified (e.g. a check could not run), record it as not met with the reason in evidence, and return.
"""


def build_verifier(
    *,
    worktree: Path,
    shell_env: dict[str, str],
    pinned: Sequence[str] = (),
    **model_kw: Any,
) -> Agent[None, VerifyResult]:
    """A WRITABLE ``Coder`` turn that runs the repo's checks and judges the change against a rubric.

    Writable (not the read-only reviewer): verify must execute the suite. It reuses the implement
    coder builder (file tools + shell + RepoContext + Planning), so dependency installs and test
    runs work exactly as they do during implementation. ``shell_env`` is the parent-resolved
    ``shell_safe`` set threaded into the Coder's Shell (see ``implement.agent._coder_shell_env``).
    The system prompt opens with ``<role>`` + the review-lens staff sections; ``pinned`` (sandbox,
    task, requirements, repo guide) are appended verbatim after the body. ``model_kw`` are the
    ``AgentParams`` fields.
    """
    return _coder_agent(
        output_type=VerifyResult,
        role=_VERIFY_ROLE,
        kind="reviewer",
        instructions=_VERIFY_INSTRUCTIONS,
        pinned=pinned,
        worktree=worktree,
        shell_env=shell_env,
        **model_kw,
    )
