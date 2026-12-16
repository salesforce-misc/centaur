"""Shared prompt assembly: semantic section fences for every agent's system and user prompt.

pydantic-ai pins ``Agent(instructions=...)`` as the SYSTEM prompt (never compacted), while the
``agent.run(prompt)`` USER prompt can be compacted mid-run. So every agent is laid out the same way:

- system: ``<role>``, the staff-engineer sections for the agent's nature (:func:`staff_sections`),
  the agent body, the ``<budget>`` section with the turn's resolved numbers
  (:func:`budget_section`), then the run-stable pinned context — ``<sandbox>``, ``<task>``,
  ``<requirements>``, ``<plan>``, ``<repo_guide>``, ``<context_repos>`` — each a separate
  instruction entry;
- user: ``<instructions>`` (the turn directive) plus volatile ``<steering>`` (review feedback,
  caller context, ...), and a named fence such as ``<plan_under_review>`` / ``<story>`` /
  ``<transcript>`` where the agent needs one (:func:`user_prompt`).

There is deliberately NO outer ``<prompt>`` wrapper: Coder appends its own guidance and RepoContext
appends the repo's AGENTS.md, so our text is never the whole system prompt. Every helper here is
pure and deterministic, and none of them ``.format()`` a body, so literal braces in a repo guide or
plan pass through verbatim.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

StaffKind = Literal["author", "reviewer", "core"]


def fence(tag: str, body: str) -> str:
    """``<tag>\\n{body}\\n</tag>``, or ``""`` for a blank body (so an absent section vanishes)."""
    text = body.strip("\n")
    if not text.strip():
        return ""
    return f"<{tag}>\n{text}\n</{tag}>"


STAFF_MODE_CORE = """\
Work as a staff engineer. No sycophancy, no filler, no restating the question: front-load the
answer (or the diff) and keep the rest short. Verify types, paths and behaviour against the actual
repository before relying on them; never assert what you have not checked. If you spot a hidden
flaw or a materially simpler path, flag it in two lines before you write anything else."""

SIMPLICITY = """\
Make the smallest clean change that fully meets the requirements. No speculative abstraction,
configuration or extension points without a present need; simple, explicit code wins."""

SURGICAL = """\
Touch only the files the change needs. No drive-by refactors, renames or reformatting of
unrelated code; match the surrounding style and conventions."""

DRY = """\
Reuse and generalize existing helpers instead of duplicating logic; keep one source of truth for
each fact."""

SIMPLICITY_LENS = """\
Flag unnecessary complexity (speculative abstraction, needless indirection) only when it is a real
correctness or scope problem for this change — never as a nitpick or style preference."""

SURGICAL_LENS = """\
Flag scope creep (files or refactors the change does not need) only when it is a real correctness
or scope problem — never as a nitpick."""

DRY_LENS = """\
Flag duplicated logic that should reuse an existing helper only when the duplication is a real
correctness or scope risk (two sources of truth that can drift) — never as a nitpick."""

TESTING_POLICY = """\
Add or change automated tests ONLY when the change introduces new behaviour or changes existing
behaviour. Writing no tests is a valid, complete outcome; say why in your summary.
- Never write a test to prove something was removed (asserting that a symbol, file, flag, config
  key or string is absent). When behaviour is removed, delete or update the tests that covered it.
- A behaviour-preserving refactor needs no new tests: the existing tests are its safety net and
  should pass unchanged.
- Docs, comments, formatting and config-only changes need no tests.
- Every test must be meaningful: it guards behaviour a caller relies on and would catch a realistic
  regression. Never write a test for its own sake, to raise a count, to restate the implementation,
  or to pin incidental details (exact wording, literal values, internal call order)."""

TESTING_LENS = """\
Missing tests are a finding only when the change adds or changes behaviour that no test covers. A
change that removes code, refactors without changing behaviour, or touches only docs or config
needs no new tests: do not request them. Flag tests (or planned test cases) that only assert that
something is absent, restate the implementation, or pin incidental details, and ask for them to be
dropped. Deleting or updating tests for behaviour the change deliberately removes is correct, not
weakening."""

TOOL_LESS_SANDBOX_NOTE = """\
You run in a sandbox with no filesystem, no network except the model provider, and no tools: judge
only from the text you are given, and return the structured result directly."""


def staff_sections(kind: StaffKind) -> list[str]:
    """The fenced staff-engineer sections for an agent's nature.

    ``author`` (code/plan-writing agents) gets the full authoring voice; ``reviewer`` gets the same
    ``<staff_mode>`` core with simplicity/surgical/dry reframed as review lenses; ``core``
    (tool-less judges, discover/warmup) gets only ``<staff_mode>``.
    """
    core = fence("staff_mode", STAFF_MODE_CORE)
    if kind == "core":
        return [core]
    if kind == "author":
        bodies = (SIMPLICITY, SURGICAL, DRY)
    else:
        bodies = (SIMPLICITY_LENS, SURGICAL_LENS, DRY_LENS)
    tags = ("simplicity", "surgical", "dry")
    return [core, *(fence(tag, body) for tag, body in zip(tags, bodies, strict=True))]


def testing_section(kind: Literal["author", "reviewer"]) -> str:
    """The fenced ``<testing>`` policy: when tests are warranted and what makes one meaningful.

    One policy, two voices: ``author`` (planner, test author, implementer) is told when to write
    tests; ``reviewer`` (plan reviewer, implement reviewer) is told when to ask for them and which
    tests to push back on. Pinned by every agent that writes, plans or judges tests, so a reviewer
    cannot re-request tests the policy tells an author not to write.
    """
    return fence("testing", TESTING_POLICY if kind == "author" else TESTING_LENS)


def system_base(role: str, kind: StaffKind, body: str) -> list[str]:
    """The leading system entries: ``<role>``, the staff sections for ``kind``, then ``body``.

    ``body`` is the agent-specific operating text, already formatted by the caller.
    """
    return [fence("role", role), *staff_sections(kind), body]


def budget_section(
    *, request_limit: int, warning_start: int, soft_request_limit: int, tool_retries: int
) -> str:
    """``<budget>``: the turn's resolved request budget, stated with its actual numbers.

    The ONE rendering of the budget every agent sees up front (via ``AgentParams.budget_prompt``),
    matching what its capabilities enforce: the hard limit, when the warnings start, when the
    exploration tools are withdrawn, and the tool-retry cap.
    """
    return fence(
        "budget",
        f"You have a hard limit of {request_limit} model requests for this turn; each model "
        "request (a reasoning step plus its tool calls) counts as one. Reaching the limit fails "
        "the turn and discards your work.\n"
        f'- From request {warning_start} you receive "N/M requests used; K remaining" warnings; '
        f"they become CRITICAL at request {soft_request_limit}. On a warning, stop exploring and "
        "move to your result.\n"
        f"- From request {soft_request_limit} your exploration tools are withdrawn: produce your "
        "structured output with what you have.\n"
        f"- A failing tool call or an invalid output is retried at most {tool_retries} times; "
        "past that cap the turn fails.",
    )


def sandbox_section(job: Mapping[str, Any]) -> str:
    """The payload's parent-rendered ``sandbox_protocol`` as a ``<sandbox>`` section (or ``""``)."""
    return fence("sandbox", str(job.get("sandbox_protocol") or ""))


def context_repos_section(job: Mapping[str, Any]) -> str:
    """The payload's read-only ``context_repos`` as a ``<context_repos>`` section (or ``""``)."""
    repos = [str(entry["repo"]) for entry in job.get("context_repos") or ()]
    if not repos:
        return ""
    listing = "\n".join(f"- {repo}" for repo in repos)
    return fence(
        "context_repos",
        "Read-only reference repositories are available besides the target repo. Read them with "
        "the `context_list_directory`, `context_read_file` and `context_find_files` tools, passing "
        "one of these repo names plus a path relative to its root (the target-repo file tools "
        "cannot see them):\n" + listing,
    )


def task_section(
    *, task_id: str, target_repo: str, target_branch: str = "", base_sha: str = ""
) -> str:
    """``<task>``: the task id plus the identity fields that are set."""
    lines = [
        f"{label}: {value}"
        for label, value in (
            ("Task id", task_id),
            ("Target repo", target_repo),
            ("Target branch", target_branch),
            ("Base sha", base_sha),
        )
        if value
    ]
    return fence("task", "\n".join(lines))


def requirements_section(text: str) -> str:
    """The parent-rendered requirements as ``<requirements>``, marked authoritative (or ``""``)."""
    if not text.strip():
        return ""
    return fence(
        "requirements",
        "These requirements are authoritative: the change must satisfy every AC-N.\n\n" + text,
    )


def plan_section(markdown: str) -> str:
    """The approved plan's markdown view as ``<plan>`` (or ``""``)."""
    return fence("plan", markdown)


def repo_guide_section(text: str) -> str:
    """The discovered repo guide as ``<repo_guide>`` (or ``""``)."""
    return fence("repo_guide", text)


def pinned(*sections: str) -> list[str]:
    """The non-empty sections, in order (so an absent section adds no empty instruction entry)."""
    return [s for s in sections if s]


def user_prompt(instructions: str, steering: Iterable[str] = (), **extra_fences: str) -> str:
    """``<instructions>`` + ``<steering>`` (non-blank items; omitted when none) + named fences."""
    notes = [s.strip() for s in steering if s and s.strip()]
    parts = [
        fence("instructions", instructions),
        fence("steering", "\n\n".join(notes)),
        *(fence(tag, body) for tag, body in extra_fences.items()),
    ]
    return "\n\n".join(p for p in parts if p)
