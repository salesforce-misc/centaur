"""Plan identity, the canonical typed plan, and one-way markdown rendering.

The planning agent returns :class:`PlanContent` (structured fields). The canonical plan is
:class:`StoredPlan` — ``PlanContent`` plus metadata — stored as a durable row in the ``plan`` table
of ``state.db`` (keyed by ``task_id``; see :mod:`centaur.state`), which revise reads and rewrites
symmetrically (typed in, typed out; no markdown parsing in the loop). There are **no plan files on
disk**: :func:`render_plan` produces a human-readable markdown view on demand — for a tool response
payload (``centaur_plan`` / ``centaur_manifest_get``), never a file — and that view is **never
parsed back**: it is a view, not a source. No agent prose controls the plan's shape, and no I/O
lives in this module.

The markdown view follows a unified-RFC shape: a title, YAML front matter (for human context only),
an executive summary, details, the task's requirements (rendered from the separate
``requirements`` row for human context — the plan itself stores NO acceptance criteria; they are
authoritative only in that row), open questions, and tests.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from centaur.requirements import Requirements, render_requirements_markdown

# A task id is used VERBATIM as the git branch name, the worktree path segment and the session
# lock-file name (see ``branch_name`` and ``workspace``), so it must be a safe git ref + filesystem
# segment, not arbitrary text: any safe branch/path token, i.e. any non-empty token of letters,
# digits, dot, underscore and dash, not starting with a dash or dot and not ending in ``.lock`` or
# ``.`` (git ref rules). An id like ``fix-login-timeout`` matches.
TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# The client-facing description of every MCP tool's ``task_id`` parameter (one source of truth).
TASK_ID_DESCRIPTION = (
    "Task id: a caller-chosen handle for this task. It is used verbatim as the git branch name and "
    "worktree directory, so it must be a safe branch/path token (letters, digits, '.', '_', '-'; "
    "starting alphanumeric; not ending in '.' or '.lock'). Use a short descriptive name such as "
    "fix-login-timeout, or fix-login-timeout-api / fix-login-timeout-ui when one change is split "
    "into several tasks (one task = one repo = one PR). Reusing an id reattaches to that task; an "
    "abandoned id cannot be reused."
)
# Conventional-commit-style change roles the PR title is prefixed with.
PLAN_ROLES = ("docs", "fix", "chore", "feat")
_SLUG_STRIP = re.compile(r"[^a-z0-9]+")
PlanStatus = str  # "draft" | "approved"
PLAN_STATUS_DRAFT = "draft"
PLAN_STATUS_APPROVED = "approved"


class PlanContent(BaseModel):
    """The structured plan the agent returns; the graph renders it into the ADR template.

    It carries no acceptance criteria: those are the task's authoritative requirements (the
    ``requirements`` row), given to the planner as input, never restated here.
    """

    model_config = ConfigDict(extra="ignore")

    role: str = Field(
        default="feat",
        description="Change role for the PR title prefix: one of docs, fix, chore, feat.",
    )
    title: str = Field(
        min_length=1,
        description="A terse, few-word description of the change (the PR title text).",
    )
    executive_summary: str = Field(
        min_length=1, description="A short paragraph summarising the plan."
    )
    details: str = Field(
        min_length=1,
        description="The main plan body as GitHub-flavoured markdown (no front matter).",
    )
    open_questions: list[str] = Field(
        default_factory=list, description="Unresolved questions or decisions needed."
    )
    components: list[str] = Field(
        default_factory=list, description="Affected components/modules (front-matter metadata)."
    )
    related: list[str] = Field(
        default_factory=list, description="Related links: other ADRs, docs, or issues."
    )
    # Testability is a planning judgment (the planner already reasons over the requirements' AC), so
    # it lives in the plan rather than being re-derived by a separate implement turn. The implement
    # graph's TDD gate reads these directly from the approved plan. The default is False so "no
    # tests" is the baseline a plan must argue its way out of: removals, refactors, docs and config
    # changes need no new tests, and a True default biased planners into requiring them.
    tests_required: bool = Field(
        default=False,
        description=(
            "Whether automated tests should be written BEFORE implementation (lightweight TDD). "
            "True only when the change introduces new behaviour or changes existing behaviour; "
            "False for removals, behaviour-preserving refactors, docs and config/chore changes. "
            "When True, populate test_plan."
        ),
    )
    test_plan: list[str] = Field(
        default_factory=list,
        description=(
            "When tests_required, the specific behaviours/cases the tests must cover. A separate "
            "test-author turn writes exactly these as failing tests before implementation. Empty "
            "when tests_required is False."
        ),
    )


class PlanReviewFinding(BaseModel):
    """One issue the plan reviewer wants the planner to address."""

    observation: str = Field(min_length=1, description="What is unaddressed, wrong, or unverified.")
    suggestion: str = Field(min_length=1, description="The concrete change the planner should do.")
    location: str = Field(default="", description="Repo path or plan area the finding refers to.")


class PlanReview(BaseModel):
    """The plan reviewer's verdict on a draft, judged against the code + requester context.

    The reviewer grounds in the same read-only checkout as the planner. It is NOT pedantic: it only
    requires that every requested item is addressed and there are no critical problems, and it
    answers the plan's open questions where the code lets it. ``approve`` means consensus with the
    planner — the plan is then auto-approved (implementation is still a separate, gated tool call).
    """

    verdict: str = Field(description='"approve" or "request_changes".')
    summary: str = Field(min_length=1, description="A short paragraph: the review's assessment.")
    answered_questions: list[str] = Field(
        default_factory=list,
        description=(
            "Open questions the reviewer resolved from the code, each as 'question -> answer'. "
            "Fed back to the planner so the final plan's open_questions shrink."
        ),
    )
    findings: list[PlanReviewFinding] = Field(
        default_factory=list, description="Changes the planner must make; empty when approved."
    )

    @property
    def approved(self) -> bool:
        return self.verdict.strip().lower() == "approve"


class StoredPlan(BaseModel):
    """The canonical plan: the model's content plus metadata, stored as a ``state.db`` ``plan`` row.

    Revise reads this, feeds ``content`` back to the model, and writes it again — symmetric, with no
    markdown parsing in the loop. :func:`render_plan` renders a markdown view from it for humans
    (returned in a tool payload, never written to a file) and that view is never read back.

    The fields map 1:1 to the ``plan`` table columns (``task_id`` the PK, ``content`` the
    ``PlanContent`` JSON, the rest their own columns); see :mod:`centaur.state`. The plan carries
    no ``target_repo``: the manifest owns it, and a copy here could desync (a caller that needs it
    reads the manifest). The branch is the bare task id and the PR title is composed from
    ``content.role``/``content.title``. ``repo_key`` and the PR branch are derived from identity
    elsewhere, never stored on the plan.
    """

    model_config = ConfigDict(extra="ignore")

    task_id: str
    target_branch: str = ""
    status: PlanStatus = PLAN_STATUS_DRAFT  # "draft" | "approved" (approved gates implementation)
    author: str = "centaur"
    created: str = ""
    modified: str = ""
    # Target-repo commit SHA the plan was grounded against (drift reasoning at implementation).
    plan_commit: str = ""
    content: PlanContent
    # Reviewer findings still standing when the draft review loop exhausted its iterations (empty
    # when the reviewer approved, or the loop is disabled). Surfaced for the human in the rendered
    # markdown view.
    unresolved_review: list[PlanReviewFinding] = Field(default_factory=list)

    @property
    def approved(self) -> bool:
        return self.status.strip().lower() == PLAN_STATUS_APPROVED

    @property
    def pr_title(self) -> str:
        """The composed PR/commit title (``[role]: [title]``) implement mirrors."""
        return pr_title(self.content.role, self.content.title)


def validate_task_id(value: str) -> str:
    """Return the task id unchanged, or raise if it is not a safe branch/path token.

    The id becomes the branch name, worktree dir and lock-file name verbatim, so it must be a valid
    git ref and filesystem segment: any token of letters/digits/dot/underscore/dash that starts
    with an alphanumeric and does not end in ``.`` or ``.lock`` is accepted
    (e.g. ``fix-login-timeout``).
    """
    if not TASK_ID.fullmatch(value) or value.endswith((".", ".lock")):
        raise ValueError(
            "task_id must be a safe branch/path token: letters, digits, '.', '_', '-', "
            "starting alphanumeric and not ending in '.' or '.lock' (e.g. fix-login-timeout); "
            f"got {value!r}"
        )
    return value


def slugify(value: str, *, fallback: str = "plan", max_length: int = 60) -> str:
    """Lowercase ASCII slug safe for a filename; never empty."""
    slug = _SLUG_STRIP.sub("-", value.strip().lower()).strip("-")
    slug = slug[:max_length].strip("-")
    return slug or fallback


def utc_timestamp(now: datetime | None = None) -> str:
    """Compact UTC stamp (``YYYYMMDDTHHMMSSZ``) used for plan timestamps and the drafted year."""
    moment = now or datetime.now(UTC)
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def normalize_role(role: str) -> str:
    """A valid PR-title role (docs|fix|chore|feat); defaults to ``feat`` for anything unknown."""
    candidate = role.strip().lower()
    return candidate if candidate in PLAN_ROLES else "feat"


def pr_title(role: str, title: str) -> str:
    """Compose the PR/commit title: ``[role]: [title]`` (role normalized).

    No task id or tracker tag is added; add any issue reference to the PR title yourself.
    """
    return f"{normalize_role(role)}: {title.strip()}"


def branch_name(task_id: str) -> str:
    """The branch an implementation PR is pushed on: the task id, verbatim.

    Deterministic by design: the branch is a pure function of the task id, with NO plan-derived
    slug. A remote reconstruction of plan -> implement -> land re-derives the SAME branch even when
    the plan title has since changed, so ``origin/<branch>`` is found and the one-task = one-PR
    contract holds.
    """
    return task_id


def render_plan(
    stored: StoredPlan,
    requirements: Requirements | None = None,
    *,
    include_requirements: bool = True,
) -> str:
    """Render a human-readable markdown view from a :class:`StoredPlan`. One-way; never parsed back.

    Produces markdown for a tool RESPONSE payload (``centaur_plan`` draft/revise, and the full-plan
    field of ``centaur_manifest_get``), never a file — the canonical plan is the ``state.db`` row.
    The front matter is for human context only (the row is the source of truth), so this is a pure
    view: no code recovers fields from it. ``target_repo`` is not stored on the plan, so the front
    matter omits it (a reader gets it from the manifest). ``plan_commit`` is surfaced so a reader
    can see the target-repo commit the plan was grounded against. ``requirements`` (the separate
    requirements row) renders as a ``## Requirements`` section (``_None._`` when absent).

    ``include_requirements=False`` skips the ``## Requirements`` section entirely: agent prompts pin
    the requirements separately under ``<requirements>``, so the plan view they pin (``<plan>``) or
    review (``<plan_under_review>``) must not render the AC a second time. The default output is
    the full tool-response view.
    """
    content = stored.content
    header = _front_matter(
        {
            "task_id": stored.task_id,
            "role": normalize_role(content.role),
            # The human-readable PR title the implement run mirrors.
            "title": pr_title(content.role, content.title),
            "target_branch": stored.target_branch,
            "plan_commit": stored.plan_commit,
            "status": stored.status,
            "author": stored.author,
            "created": stored.created,
            "modified": stored.modified,
            "components": list(content.components),
            "related": list(content.related),
        }
    )
    # Tests is the one section rendered from its own fields with an intent line: when tests are not
    # required there is nothing to list, so say so plainly rather than rendering an empty bullet.
    if content.tests_required:
        tests_body = "Tests are written first (TDD):\n\n" + _bullets(content.test_plan)
    else:
        tests_body = "Automated tests are not required for this change."
    sections = [
        f"# {content.title.strip()}",
        "## Executive summary\n\n" + content.executive_summary.strip(),
        "## Details\n\n" + content.details.strip(),
    ]
    if include_requirements:
        sections.append(
            "## Requirements\n\n"
            + (
                render_requirements_markdown(requirements)
                if requirements is not None
                else "_None._"
            )
        )
    sections += [
        "## Open questions\n\n" + _bullets(content.open_questions),
        "## Tests\n\n" + tests_body,
    ]
    # Only rendered when the review loop exhausted with findings still open (approved plans and
    # single-turn drafts have none), so a human sees what the reviewer could not get resolved.
    if stored.unresolved_review:
        findings = "\n".join(
            f"- {f.observation} -> {f.suggestion}" + (f" ({f.location})" if f.location else "")
            for f in stored.unresolved_review
        )
        sections.append("## Unresolved review findings\n\n" + findings)
    return f"{header}\n" + "\n\n".join(sections) + "\n"


def _bullets(items: list[str]) -> str:
    cleaned = [item.strip() for item in items if item.strip()]
    return "\n".join(f"- {item}" for item in cleaned) if cleaned else "_None._"


def _front_matter(fields: dict[str, object]) -> str:
    lines: list[str] = []
    for key, value in fields.items():
        if isinstance(value, list):
            lines.append(f"{key}: {json.dumps([str(item) for item in value])}")
        else:
            lines.append(f'{key}: "{_escape(str(value))}"')
    return "---\n" + "\n".join(lines) + "\n---\n"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
