"""The planning agent, composed from pydantic-ai-harness capabilities.

This runs *inside* the nono sandbox (the child process). It grounds the plan in a **read-only
checkout of the target repo** mounted in the sandbox, using the harness coding capabilities
(``FileSystem`` read-only, ``RepoContext``) over a ``LocalWorkspace``. ``RepoContext`` autoloads the
repo's own ``AGENTS.md``/``CLAUDE.md`` (root + nested) — the deterministic context a coding harness
sees.

Optional read-only reference repositories (the operator's ``context_repos``) are shallow clones the
parent mounts as extra read roots; when the child passes ``context_roots``, the agent reads them
through the ``context_*`` toolset (:mod:`centaur.agents.context_repos`). The target checkout stays
the primary grounding.

The per-turn request budget is one stack every agent builds through :class:`AgentParams`: the hard
cap is ``UsageLimits.request_limit`` on the run (the backstop that throws ``UsageLimitExceeded``);
``WarnNearLimits`` injects escalating request-scoped budget warnings from ``warning_start`` (URGENT)
that turn CRITICAL at ``soft_request_limit``, where ``EnforceSoftLimit`` withdraws the exploration
tools, so the model lands softly instead of exploring into the hard cap.

The system prompt is laid out by :mod:`centaur.agents.prompting`: ``<role>``, the staff sections
(authoring voice for the planner, review lenses for the reviewer), the agent body, the
``<budget>`` section (:meth:`AgentParams.budget_prompt`), then the run-stable ``pinned`` sections
the child supplies (``<sandbox>``, ``<task>``, ``<requirements>``), each a separate,
unformatted instruction entry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness import FileSystem, RepoContext, WarnNearLimits

from centaur.agents.context import context_capabilities, record_context_usage
from centaur.agents.context_repos import context_repo_toolset
from centaur.agents.prompting import budget_section, system_base, testing_section
from centaur.plans import PlanContent, PlanReview

_ROLE = """\
You are a staff engineer writing an implementation plan (an ADR-style design doc) for a change to
the TARGET REPOSITORY, which is checked out read-only in your workspace. You return the plan as
structured fields."""

_INSTRUCTIONS = """\
Ground the plan in the ACTUAL code. Work primarily from the checked-out target repo using the file
tools (`read_file`, `list_directory`, `search_files`, `find_files`): they are exact, fast, and the
repo's `AGENTS.md`/`CLAUDE.md` guidance has already been loaded for you. Read the files you will
change and the key tests that cover them, enough to cite concrete names and locations — then stop
exploring and write. Depth beyond what the plan needs is wasted budget.

Read files in LARGE chunks: call `read_file` once per file for the whole file (or a big range), not
repeatedly for a few lines at a time. Re-reading the same file in small overlapping slices wastes
your request budget and bloats context; if you have already read a file, work from what you have
rather than re-reading narrow windows of it.

`read_file`'s `offset` is 0-based (a count of lines to SKIP), while the line numbers shown are
1-based: to start at line N, pass `offset=N-1`. The last line of an F-line file is `offset=F-1`;
passing `offset=F` (or more) is past end-of-file and ERRORS, and each such error counts against
your limited tool-retry budget. Read whole files instead of probing the end: do not re-issue reads
at the end of a file you already have, and never page one line at a time.

When read-only reference repositories are listed in a `context_repos` section, read them with the
`context_*` tools only for what the target checkout cannot show; the target repo stays primary.

IMPORTANT about results: an EMPTY search means "no hit for THIS query," never "this does not exist."
Broaden or re-scope rather than concluding code is absent or inventing a path. If you still cannot
find something, say so in `open_questions` instead of guessing. You are writing a plan, not
reviewing every line.

Do not assert facts you have not verified in the checked-out code. In particular: cite a line number
only for a line you actually read this turn (they drift fast), and do not claim two references are
the same object, that a value is cleared/unused, or that a symbol is absent unless you have read the
code that shows it. If a step DEPENDS on such a fact you could not confirm, write it as an item in
`open_questions` ("confirm that X") rather than stating it as settled in `details`.

The requester's focus hints (under <steering>) are INSTRUCTION FOR YOU, not text to reproduce.
Follow their directions and constraints; do not paste the requester's wording (e.g. a "do not call
it X" style instruction) into any field. The plan should read as your own design doc, as if the
constraint were simply honoured — a reader of the plan never sees the requester's instructions.

The task's requirements (a description plus acceptance criteria named AC-1..AC-N, pinned below
as the `requirements` section) are authoritative: the plan must satisfy every AC-N. Do not restate,
rename or re-derive them — they are stored separately and rendered alongside your plan. The
requester's focus hints are only additional guidance.

Return structured fields (not a whole document; the ADR is rendered from your fields):
- role: the change's conventional role, exactly one of: docs, fix, chore, feat.
- title: a terse, few-word description of the change (e.g. "add widget retry backoff"). This becomes
  the PR title, so keep it short and imperative; no task id or issue key, no role prefix (the
  role is added).
- executive_summary: a short paragraph a reader can skim
- details: the main plan as GitHub-flavoured markdown — context/problem, proposed approach with the
  key files/modules to change (cite repo + path), a step-by-step implementation plan, and
  risks/trade-offs. Do NOT put a testing section in `details` (tests go in `test_plan`), and do NOT
  repeat the requirements, acceptance criteria or open questions as headings here — those are
  rendered separately, so duplicating them produces two of each section in the document.
- open_questions: unresolved questions or decisions needed (empty if none)
- components: affected components/modules
- related: related links (other ADRs, docs, or issues)
- tests_required: whether a separate agent writes automated tests BEFORE implementation
  (lightweight TDD). It defaults to False. Set it True ONLY when the change introduces new behaviour
  or changes existing behaviour (see the `testing` section). Keep it False for removals (deleting
  code, flags, config or dead paths), behaviour-preserving refactors, docs, and config/chore
  changes. Tests that covered removed behaviour are deleted or updated as part of the change itself
  (say so in `details`), never specified here.
- test_plan: when tests_required is True, the behaviours the tests should cover (the test-author
  agent works from these). This is the ONLY place testing belongs; it is rendered as the plan's
  Tests section. List only cases that guard behaviour a caller relies on, described as behaviour to
  verify ("the hover target highlights its chart"). Never list an absence or an implementation
  detail (do NOT write cases like "assert the hex value is not referenced": that pins the very
  detail the change means to avoid pinning). Empty when tests_required is False.

Do NOT include YAML front matter or a top-level title inside `details`; those are added for you.
When revising, the current plan arrives as markdown under <plan_under_review> (its front matter and
sections map back onto these fields); apply the feedback faithfully and keep the rest intact.
"""

_REVIEW_ROLE = """\
You are a staff engineer REVIEWING an implementation plan (an ADR-style design doc) for a change to
the TARGET REPOSITORY, which is checked out read-only in your workspace. Another engineer wrote the
plan; you check it against the ACTUAL code and the task's requirements, not rewrite it, and
return a structured review."""

_REVIEW_INSTRUCTIONS = """\
The plan arrives as markdown under <plan_under_review> in the user prompt; the authoritative
requirements (description plus acceptance criteria AC-1..AC-N) are pinned below as the
`requirements` section; optional requester focus hints ride under <steering>. Ground the work in
the real repo with the file tools (`read_file`, `list_directory`, `search_files`, `find_files`),
and read any listed `context_repos` with the `context_*` tools only when the target checkout cannot
show something. Read in LARGE chunks; do not thrash narrow windows.

Your ONLY responsibilities:
- Confirm every acceptance criterion (each AC-N) is actually addressed by the plan.
- Confirm there are no CRITICAL problems: a step that cannot work as written, a cited file/symbol
  that does not exist or does not do what the plan claims, a missing piece that blocks the change, a
  claim that is factually wrong against the code.
- ANSWER the plan's open questions where the code lets you, and surface anything the planner missed.
- Confirm the plan's testing decision follows the `testing` section: tests are required only when
  the change adds or changes behaviour, and no Tests case merely asserts an absence or pins an
  implementation detail. A wrong testing decision IS grounds for request_changes.

Do NOT be pedantic. Style preferences, wording, alternative-but-equivalent approaches, and nice-to-
haves are NOT grounds for changes. If the plan is sound and complete, APPROVE it — approval means
you and the planner agree the plan is ready, and there is no risk in approving because a human still
triggers implementation separately.

Return structured fields:
- verdict: "approve" when the plan addresses the request and has no critical issues; otherwise
  "request_changes".
- summary: a short paragraph on your assessment.
- answered_questions: for each of the plan's open questions you can resolve from the code, a string
  "<question> -> <answer>". These are handed back to the planner so the final plan can drop them.
- findings: ONLY for request_changes — each a concrete, critical issue with an observation (what is
  wrong/unaddressed), a suggestion (the specific change), and a location (repo path or plan area).
  Empty when you approve. Do not file findings for nitpicks.

Do not paste the requester's wording into your output; your review is your own assessment.
"""


@dataclass(frozen=True)
class AgentParams:
    """The model/budget/loop/instrument knobs every agent builder shares (one source of truth).

    Grounding/output args (checkout, context roots, shell env, pinned sections) are NOT part of
    it. Every budget field is required: the values come from the resolved config (``config.py`` is
    the single home for defaults, via the turn payload), never from a builder default. The budget
    capabilities and the ``<budget>`` prompt section are both derived here, so they cannot disagree.
    """

    model: Model
    settings: ModelSettings
    request_limit: int
    soft_request_limit: int
    warning_start: int
    tool_retries: int
    loop_window: int
    loop_repeated_call_threshold: int
    loop_repeated_result_threshold: int
    instrument: Any = None

    def budget_capabilities(self, *, summarize: bool = False) -> list[Any]:
        """The shared budget + loop stack: ``WarnNearLimits`` then :func:`context_capabilities`.

        Warnings start at ``warning_start`` (URGENT) and turn CRITICAL exactly at the soft limit,
        where ``EnforceSoftLimit`` withdraws the exploration tools. The one home of the
        threshold math. On a tool-less turn the tool-related pieces stay inert.
        """
        return [
            WarnNearLimits(
                max_iterations=self.request_limit,
                warning_threshold=self.warning_start / self.request_limit,
                critical_remaining_iterations=self.request_limit - self.soft_request_limit,
            ),
            *context_capabilities(
                model=self.model,
                soft_request_limit=self.soft_request_limit,
                loop_window=self.loop_window,
                loop_repeated_call_threshold=self.loop_repeated_call_threshold,
                loop_repeated_result_threshold=self.loop_repeated_result_threshold,
                summarize=summarize,
            ),
        ]

    def budget_prompt(self) -> str:
        """The ``<budget>`` system-prompt section with these exact numbers."""
        return budget_section(
            request_limit=self.request_limit,
            warning_start=self.warning_start,
            soft_request_limit=self.soft_request_limit,
            tool_retries=self.tool_retries,
        )


def _grounded_agent(
    *,
    name: str,
    output_type: type[Any],
    instructions: Sequence[str],
    target_worktree: Path,
    params: AgentParams,
    context_roots: Mapping[str, Path] | None = None,
) -> Agent[None, Any]:
    """A read-only, code-grounded agent over the target checkout (+ optional context repos).

    Shared by the planner and the plan reviewer: both ground identically (``LocalWorkspace`` +
    ``FileSystem`` read-only, ``RepoContext``, plus the ``context_*`` toolset when
    ``context_roots`` is non-empty) and
    carry the same budget/loop/output-cap stack, differing only in ``name``, ``output_type``,
    ``instructions`` (the ordered system entries: base + pinned), and ``params`` (the model and
    budgets). Factored so the two can never drift apart.
    """
    p = params
    context_toolset = context_repo_toolset(context_roots or {})
    agent: Agent[None, Any] = Agent(
        p.model,
        # PromptedOutput: the schema rides in the prompt and the model's text reply is parsed +
        # validated — no forced tool_choice, so it works across every backend. See agents/model.py.
        output_type=PromptedOutput(output_type),
        instructions=list(instructions),
        name=name,
        capabilities=[
            LocalWorkspace(str(target_worktree), read_only=True),
            FileSystem(read_only=True),
            RepoContext(walk_up="repo_root"),
            *p.budget_capabilities(),
        ],
        toolsets=[context_toolset] if context_toolset is not None else [],
        retries=p.tool_retries,
        model_settings=p.settings,
    )
    # In 2.68 instrumentation is a settable attribute (there is no __init__ kwarg).
    agent.instrument = p.instrument if p.instrument is not None else False
    # Record ReportContextUsage readings onto the trace (no-op when tracing is off).
    record_context_usage(agent)
    return agent


def build_planner(
    *,
    target_worktree: Path,
    pinned: Sequence[str] = (),
    context_roots: Mapping[str, Path] | None = None,
    **model_kw: Any,
) -> Agent[None, PlanContent]:
    """Construct the planning agent over a read-only target checkout (+ optional context repos).

    Grounding (see :func:`_grounded_agent`): the read-only target checkout is the primary path;
    ``context_roots`` (repo name -> read-only clone) add the ``context_*`` tools;
    ``WarnNearLimits`` + the context stack bound the budget. Returns structured
    :class:`PlanContent`; the graph renders the ADR from it. ``pinned`` are fenced run-stable
    sections appended verbatim to the system prompt after the base; ``model_kw`` are the
    :class:`AgentParams` fields.
    """
    params = AgentParams(**model_kw)
    return _grounded_agent(
        name="planner",
        output_type=PlanContent,
        instructions=[
            *system_base(_ROLE, "author", _INSTRUCTIONS),
            testing_section("author"),
            params.budget_prompt(),
            *pinned,
        ],
        target_worktree=target_worktree,
        context_roots=context_roots,
        params=params,
    )


def build_plan_reviewer(
    *,
    target_worktree: Path,
    pinned: Sequence[str] = (),
    context_roots: Mapping[str, Path] | None = None,
    **model_kw: Any,
) -> Agent[None, PlanReview]:
    """Construct the plan reviewer: planner-identical grounding; returns :class:`PlanReview`.

    The reviewer reads the ACTUAL code to judge the planner's draft against the requester's context,
    answer open questions, and flag critical gaps. It is deliberately NOT pedantic (see the
    instructions): approval means consensus with the planner. Its message history is persisted
    across loop iterations by the graph, isolated from the planner's. ``model_kw`` are the
    :class:`AgentParams` fields.
    """
    params = AgentParams(**model_kw)
    return _grounded_agent(
        name="plan_reviewer",
        output_type=PlanReview,
        instructions=[
            *system_base(_REVIEW_ROLE, "reviewer", _REVIEW_INSTRUCTIONS),
            testing_section("reviewer"),
            params.budget_prompt(),
            *pinned,
        ],
        target_worktree=target_worktree,
        context_roots=context_roots,
        params=params,
    )
