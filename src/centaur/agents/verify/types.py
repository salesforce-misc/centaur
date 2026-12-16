"""Structured outputs for the verify agent, shared across the sandbox boundary.

Pure models (no I/O): the verify child returns :class:`VerifyResult`, the parent records it in the
toollog ``result`` and surfaces it in the PR body. The verdict is *self-explaining*: it states the
rubric it was held to (``criteria`` + ``criteria_met``, each a typed
:class:`~centaur.requirements.AcceptanceCriterion` carrying its ``AC-N`` name) and the objective
evidence it ran (``checks``), so a human or ``centaur_land`` can act on it without re-running
verify.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from centaur.requirements import AcceptanceCriterion


class VerifyCheck(BaseModel):
    """One objective check verify actually executed (a test/lint/type command) and its outcome."""

    model_config = ConfigDict(extra="ignore")

    command: str = Field(min_length=1, description="The command that was run.")
    passed: bool = Field(description="Whether the command exited successfully.")
    output_excerpt: str = Field(
        default="",
        description="A short excerpt of the command's output (truncated), for the human/verdict.",
    )


class CriterionVerdict(BaseModel):
    """Whether one acceptance criterion (``AC-N``) was met, with the evidence verify based it on."""

    model_config = ConfigDict(extra="ignore")

    criterion: AcceptanceCriterion = Field(
        description="The acceptance criterion judged: its AC-N name and description, as given."
    )
    met: bool = Field(description="Whether the change satisfies this criterion.")
    evidence: str = Field(
        default="",
        description="What in the diff/checks shows it met or unmet (a short, concrete pointer).",
    )


class VerifyFinding(BaseModel):
    """One issue verify wants addressed before the change ships."""

    model_config = ConfigDict(extra="ignore")

    observation: str = Field(min_length=1, description="What is wrong, risky, or unverified.")
    suggestion: str = Field(min_length=1, description="The concrete change to make.")
    location: str = Field(default="", description="File/section the finding refers to, if any.")


class VerifyResult(BaseModel):
    """The verify turn's verdict on a change: objective evidence it ran PLUS a rubric judgment.

    The value of "verify" over a diff-only "review" is that ``verdict`` is backed by ``checks`` the
    turn actually executed and judged against a ``criteria`` rubric: exactly the task's
    requirements AC (``AC-N``). With no requirements row (verify-by-PR without a manifest),
    ``criteria`` is empty and the verdict is an explicitly *unguided* general-quality judgment — so
    a reader can see it had no rubric rather than assume one. There is no caller or plan fallback.
    """

    model_config = ConfigDict(extra="ignore")

    verdict: str = Field(description='"pass" or "fail".')
    summary: str = Field(min_length=1, description="A short paragraph: the overall assessment.")
    criteria: list[AcceptanceCriterion] = Field(
        default_factory=list,
        description="The acceptance criteria judged against, echoed with their AC-N names.",
    )
    criteria_met: list[CriterionVerdict] = Field(
        default_factory=list, description="One verdict with evidence per acceptance criterion."
    )
    checks: list[VerifyCheck] = Field(
        default_factory=list, description="The objective checks verify executed, with outcomes."
    )
    findings: list[VerifyFinding] = Field(
        default_factory=list, description="Issues to fix; empty when the verdict is pass."
    )

    @property
    def passed(self) -> bool:
        return self.verdict.strip().lower() == "pass"
