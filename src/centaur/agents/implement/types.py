"""Structured outputs for the implement agents, shared across the sandbox boundary.

Pure models (no I/O): the child agents return these, and the parent graph consumes them. Kept in one
module so both ends share one schema.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class CheckTarget(BaseModel):
    """One build/test/CI entry point the ``discover`` stage found in the repo.

    A repo may expose several (unit vs. integration, a frontend and a backend toolchain, lint, a
    compile step). ``paths`` is the key to scoping: implement/verify can select the targets whose
    globs intersect the change instead of running everything.
    """

    name: str = Field(min_length=1, description='Short label, e.g. "backend unit", "web e2e".')
    kind: str = Field(
        default="test",
        description="One of: test, integration, lint, typecheck, build (free-form; test if unsure)",
    )
    command: str = Field(min_length=1, description="The command that runs this target.")
    setup: list[str] = Field(
        default_factory=list,
        description="Commands to prepare this target specifically (deps/build), if any.",
    )
    paths: list[str] = Field(
        default_factory=list,
        description="Repo-relative globs this target covers; empty means whole-repo.",
    )
    notes: str = Field(default="", description="Anything an implementer/verifier should know.")


class RepoGuide(BaseModel):
    """The ``discover`` stage's output: a terse quickstart orienting later agents in the repo.

    A cross-section of the repo's own guidance (AGENTS.md/CLAUDE.md/README), its code, and any
    context repos — distilled, NOT dumped: it is injected into the implement and verify prompts on
    every turn, so it is pure context cost and must stay terse. Proceed-soft: empty ``targets`` is
    recorded, not fatal (a docs change needs no verified test command).

    Language-agnostic: it carries no toolchain pins (the JDK is selected deterministically by the
    parent from the root pom, ``buildenv.pom_java_release``). Unknown keys in a cached guide row
    (e.g. a ``java_release`` from an older discovery) are ignored on validation.
    """

    summary: str = Field(
        default="", description="A few sentences orienting an agent: stacks, layout, how to build."
    )
    targets: list[CheckTarget] = Field(
        default_factory=list,
        description="The build/test/CI entry points found; empty if none could be verified.",
    )
    conventions: str = Field(
        default="",
        description="Terse style/tooling conventions distilled from the repo's own guidance.",
    )
    notes: str = Field(
        default="", description="How discovery was done, or what blocked parts of it."
    )


class WriteTestsResult(BaseModel):
    """What the ``write_tests`` turn produced: the failing tests the implementer must satisfy.

    Authored by a DIFFERENT agent than the one that implements the feature (lightweight TDD), so the
    tests are an independent specification rather than a self-check. Proceed-soft: a shortfall
    (``tests_fail_as_expected=False``) is recorded and carried forward, never a hard stop.
    """

    summary: str = Field(min_length=1, description="A short paragraph: what tests were written.")
    test_files: list[str] = Field(
        default_factory=list, description="Repo-relative test files created or modified."
    )
    tests_added: list[str] = Field(
        default_factory=list, description="Names/ids of the tests added, when determinable."
    )
    tests_fail_as_expected: bool = Field(
        default=False,
        description=(
            "True only if the new tests run and FAIL for the right reason (the feature is absent), "
            "not from a collection/syntax error. False is recorded and proceeds (not a hard stop)."
        ),
    )
    test_command: str = Field(
        default="",
        description="A command scoping to the new tests, if narrower than a discovered target.",
    )
    notes: str = Field(default="", description="Anything the implementer or a human should know.")


class ImplementResult(BaseModel):
    """What one ``implement`` turn produced."""

    summary: str = Field(min_length=1, description="A short paragraph: what was implemented.")
    files_changed: list[str] = Field(
        default_factory=list, description="Repo-relative paths the turn created or modified."
    )
    tests_passed: bool = Field(
        default=False, description="Whether the test command passed at the turn's end."
    )
    notes: str = Field(default="", description="Anything the reviewer or a human should know.")


class ReviewFinding(BaseModel):
    """One issue the review turn wants the implementer to address."""

    observation: str = Field(min_length=1, description="What is wrong or risky.")
    suggestion: str = Field(min_length=1, description="The concrete change to make.")
    location: str = Field(default="", description="File/section the finding refers to, if any.")


class ReviewResult(BaseModel):
    """The review turn's verdict on the current diff against the plan + acceptance criteria."""

    verdict: str = Field(description='"approve" or "request_changes".')
    summary: str = Field(min_length=1, description="A short paragraph: the review's assessment.")
    findings: list[ReviewFinding] = Field(
        default_factory=list, description="Issues to fix; empty when approved."
    )

    @property
    def approved(self) -> bool:
        return self.verdict.strip().lower() == "approve"
