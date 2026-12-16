"""The reflect judge agent: a pure reader with NO tools.

It receives a compacted transcript of one recorded model turn (rendered parent-side) plus optional
mismatch context (the plan, implement summaries, the PR diff), and returns a typed
:class:`~centaur.agents.reflect.types.JudgeResult` — findings tagged by the lever that would fix
them (``context | prompt | orchestration``). Runs inside the tightest sandbox (no filesystem roots,
no tools), so it can only reach its model provider.

Its system prompt is ``<role>`` + the ``<staff_mode>`` core + the judge body + the ``<budget>``
section + the fixed tool-less ``<sandbox>`` note
(:data:`~centaur.agents.prompting.TOOL_LESS_SANDBOX_NOTE`), then any ``pinned`` sections; the
transcript rides in the user prompt under ``<transcript>``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic_ai import Agent, PromptedOutput

from centaur.agents.context import WithdrawOrphanReadBack
from centaur.agents.planner.agent import AgentParams
from centaur.agents.prompting import TOOL_LESS_SANDBOX_NOTE, fence, system_base
from centaur.agents.reflect.types import JudgeResult

_JUDGE_ROLE = """\
You are a staff engineer JUDGING one recorded turn of an autonomous software-factory agent, from
its transcript. You return structured findings, each attributed to the lever that would fix it."""

_JUDGE_INSTRUCTIONS = """\
The turn to judge and its identity are in <instructions>, the transcript under <transcript>, and
any rubric or mismatch context under <steering>. Find where the turn wasted effort or went wrong,
and attribute each problem to ONE lever:
- context: the agent lacked information it needed, or was flooded with irrelevant information
  (e.g. re-reading the same file, searching for something that should have been provided).
- prompt: the agent's instructions steered it wrong or were ambiguous.
- orchestration: the structure around the turn (budgets, loops, stage ordering, sandbox limits) was
  the cause (e.g. hitting a request cap, a stage repeating work an earlier stage did).

For each finding give: lever, symptom (what happened), evidence (quote or cite the transcript),
turn_uuid / tool / stage (echo the ones you are given), and an optional concrete suggestion.
Report only real, evidenced problems; an efficient turn has no findings.

If MISMATCH CONTEXT is given (the plan, implement summaries, the PR diff), set `mismatch` to a short
note when what the turn did diverges from what it was supposed to do; otherwise leave it null.
"""


def build_judge(*, pinned: Sequence[str] = (), **model_kw: Any) -> Agent[None, JudgeResult]:
    """A tool-less judge agent whose output is a :class:`JudgeResult` (via ``PromptedOutput``).

    ``model_kw`` are the :class:`~centaur.agents.planner.agent.AgentParams` fields (the child-built
    model + settings from :func:`~centaur.agents.model.model_from_env`, and the resolved budget).
    The judge carries the same budget stack as every agent (remaining-request warnings, soft
    limit, loop detection, ``retries = tool_retries`` for output validation) and the same
    ``<budget>`` section; the tool-related pieces stay inert while it has no tools. The hard
    ``request_limit`` is enforced by the caller's ``UsageLimits``.
    """
    p = AgentParams(**model_kw)
    agent: Agent[None, JudgeResult] = Agent(
        p.model,
        output_type=PromptedOutput(JudgeResult),
        instructions=[
            *system_base(_JUDGE_ROLE, "core", _JUDGE_INSTRUCTIONS),
            p.budget_prompt(),
            fence("sandbox", TOOL_LESS_SANDBOX_NOTE),
            *pinned,
        ],
        name="reflect_judge",
        # The shared stack, plus a guard keeping its spill read-back tool from being offered alone.
        capabilities=[*p.budget_capabilities(), WithdrawOrphanReadBack()],
        retries=p.tool_retries,
        model_settings=p.settings,
    )
    agent.instrument = p.instrument if p.instrument is not None else False
    return agent
