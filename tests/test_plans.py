from __future__ import annotations

from datetime import UTC, datetime

import pytest

from centaur import plans


@pytest.mark.parametrize(
    "value",
    ["task-12345", "task12345", "foo", "fix-login-c", "feat.remove_widget", "A1", "task-1.2"],
)
def test_validate_task_id_accepts_safe_tokens(value: str) -> None:
    # Any safe git-ref/path token works.
    assert plans.validate_task_id(value) == value


@pytest.mark.parametrize(
    "value", ["", "-leading-dash", ".leading-dot", "has space", "a/b", "ends.", "ref.lock", "a~b"]
)
def test_validate_task_id_rejects_unsafe_tokens(value: str) -> None:
    with pytest.raises(ValueError, match="safe branch/path token"):
        plans.validate_task_id(value)


def test_slugify_is_filename_safe_and_never_empty() -> None:
    assert plans.slugify("Add the Widget Service!") == "add-the-widget-service"
    assert plans.slugify("***", fallback="plan") == "plan"
    assert len(plans.slugify("x" * 200)) <= 60


def test_utc_timestamp_is_deterministic_and_utc() -> None:
    moment = datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)
    assert plans.utc_timestamp(moment) == "20240102T030405Z"


def test_branch_name_is_the_task_id() -> None:
    # Deterministic: the branch is the task id verbatim, with no plan-derived slug, so a remote
    # reconstruction re-derives the same branch and the one-PR-per-task contract holds.
    assert plans.branch_name("task-1") == "task-1"


def test_pr_title_composes_role_and_title_with_no_id_tag() -> None:
    assert plans.pr_title("feat", "add widget retry") == "feat: add widget retry"
    # An unknown role falls back to feat; title is trimmed.
    assert plans.pr_title("invalid", "  tidy up  ") == "feat: tidy up"
    assert plans.normalize_role("DOCS") == "docs"
    assert plans.normalize_role("nonsense") == "feat"


def _content(**overrides: object) -> plans.PlanContent:
    fields: dict[str, object] = {
        "title": "Add Widget",
        "executive_summary": "Add a widget.",
        "details": "the detailed body",
        "open_questions": ["which colour?"],
        "components": ["widget", "api"],
        "related": ["task-2"],
        "tests_required": True,
        "test_plan": ["widget renders"],
    }
    fields.update(overrides)
    return plans.PlanContent(**fields)


def _stored(**overrides: object) -> plans.StoredPlan:
    fields: dict[str, object] = {
        "task_id": "task-1",
        "target_branch": "main",
        "status": "draft",
        "author": "centaur",
        "created": "20240102T030405Z",
        "modified": "20240102T030405Z",
        "content": _content(),
    }
    fields.update(overrides)
    return plans.StoredPlan(**fields)


def test_render_plan_emits_a_one_way_markdown_view() -> None:
    doc = plans.render_plan(_stored(status="approved"))
    # Front matter (human context only): scalars quoted, list fields as JSON arrays.
    assert 'status: "approved"' in doc
    # target_repo is NOT stored on the plan (owned by the manifest), so it is omitted.
    assert "target_repo:" not in doc
    assert 'target_branch: "main"' in doc
    assert 'author: "centaur"' in doc
    assert 'components: ["widget", "api"]' in doc
    assert 'related: ["task-2"]' in doc
    # role + composed PR title in the front matter.
    assert 'role: "feat"' in doc
    assert 'title: "feat: Add Widget"' in doc
    # Sections, in order.
    assert "# Add Widget" in doc
    assert "## Executive summary\n\nAdd a widget." in doc
    assert "## Details\n\nthe detailed body" in doc
    # Without a requirements row the Requirements section renders as empty.
    assert "## Requirements\n\n_None._" in doc
    assert "## Acceptance criteria" not in doc
    assert "## Open questions\n\n- which colour?" in doc


def test_render_plan_empty_lists_render_none() -> None:
    doc = plans.render_plan(_stored(content=_content(open_questions=[])))
    assert "## Requirements\n\n_None._" in doc
    assert "## Open questions\n\n_None._" in doc


def test_render_plan_has_exactly_one_tests_section() -> None:
    # Defect: a second Tests section appeared when the model also wrote testing into `details`. The
    # view renders Tests ONCE, from test_plan only; the planner is instructed to keep testing out of
    # details. Guard the single-section invariant here.
    doc = plans.render_plan(_stored(content=_content(tests_required=True, test_plan=["a", "b"])))
    assert doc.count("## Tests") == 1
    assert "## Tests\n\nTests are written first (TDD):\n\n- a\n- b" in doc


def test_render_plan_tests_not_required_states_it_plainly() -> None:
    # When tests aren't required there is nothing to list: say so, don't render an empty bullet.
    doc = plans.render_plan(_stored(content=_content(tests_required=False, test_plan=[])))
    assert "## Tests\n\nAutomated tests are not required for this change." in doc
    assert "_None._" not in doc.split("## Tests")[1]


def test_plan_review_approved_flag() -> None:
    assert plans.PlanReview(verdict="approve", summary="ok").approved is True
    assert plans.PlanReview(verdict="APPROVE", summary="ok").approved is True
    assert plans.PlanReview(verdict="request_changes", summary="no").approved is False


def test_plan_review_round_trips_through_json() -> None:
    review = plans.PlanReview(
        verdict="request_changes",
        summary="needs work",
        answered_questions=["which colour? -> blue"],
        findings=[plans.PlanReviewFinding(observation="o", suggestion="s", location="app.py")],
    )
    again = plans.PlanReview.model_validate_json(review.model_dump_json())
    assert again == review


def test_render_plan_shows_unresolved_review_findings_only_when_present() -> None:
    # No section for a clean plan.
    clean = plans.render_plan(_stored())
    assert "## Unresolved review findings" not in clean
    # When the loop exhausted with findings open, they render for the human.
    finding = plans.PlanReviewFinding(
        observation="missing retry", suggestion="add backoff", location="app.py"
    )
    doc = plans.render_plan(_stored(unresolved_review=[finding]))
    assert "## Unresolved review findings" in doc
    assert "- missing retry -> add backoff (app.py)" in doc


def test_stored_plan_round_trips_through_json_losslessly() -> None:
    # The typed plan is the source of truth, and revise reads it back with no markdown parsing. A
    # details body with nested ## headings (which a markdown round-trip would duplicate) survives
    # untouched.
    details = "## Context\n\nproblem\n\n## Approach\n\n- step one\n- step two"
    stored = _stored(content=_content(details=details))
    again = plans.StoredPlan.model_validate_json(stored.model_dump_json())
    assert again == stored
    assert again.content.details == details


def test_stored_plan_approved_flag_and_pr_title() -> None:
    draft = _stored(status="draft")
    assert draft.approved is False
    approved = draft.model_copy(update={"status": "approved"})
    assert approved.approved is True
    # The PR title the implement run mirrors is composed from role + title (no id tag).
    assert approved.pr_title == "feat: Add Widget"


def test_stored_plan_loads_a_row_carrying_unknown_keys() -> None:
    # extra=ignore: a stored plan row carrying keys the model does not define still loads.
    stored = _stored()
    legacy = stored.model_dump()
    legacy["slug"] = "add-widget"
    legacy["target_repo"] = "github.com/acme/target"
    again = plans.StoredPlan.model_validate(legacy)
    assert again == stored


def test_render_plan_renders_requirements_section_from_the_requirements_row() -> None:
    from centaur.requirements import Requirements, assign_names

    req = Requirements(
        task_id="task-1",
        description="Make the widget spin.",
        acceptance_criteria=assign_names(["it spins", "it stops"]),
    )
    doc = plans.render_plan(_stored(), req)
    assert "## Requirements" in doc
    section = doc.split("## Requirements", 1)[1].split("\n## ", 1)[0]
    assert "Make the widget spin." in section
    assert "AC-1" in section and "it spins" in section
    assert "AC-2" in section and "it stops" in section
    # The requirements section takes the AC section's place (before Open questions).
    assert doc.index("## Requirements") < doc.index("## Open questions")
    # test_plan still renders under Tests.
    assert "## Tests\n\nTests are written first (TDD):\n\n- widget renders" in doc


def test_render_plan_requirements_none_renders_none_marker() -> None:
    doc = plans.render_plan(_stored(), None)
    assert "## Requirements\n\n_None._" in doc


def test_render_plan_can_omit_the_requirements_section() -> None:
    # Prompts pin the AC separately under <requirements>, so the plan view skips its own copy.
    from centaur.requirements import Requirements, assign_names

    req = Requirements(
        task_id="task-1",
        description="Make the widget spin.",
        acceptance_criteria=assign_names(["it spins"]),
    )
    doc = plans.render_plan(_stored(), req, include_requirements=False)
    assert "## Requirements" not in doc
    assert "Make the widget spin." not in doc
    assert "## Details" in doc
    assert "## Open questions" in doc
    assert "## Tests\n\nTests are written first (TDD):\n\n- widget renders" in doc
    # Without a requirements row either, still no Requirements (not even the _None._ marker).
    bare = plans.render_plan(_stored(), include_requirements=False)
    assert "## Requirements" not in bare
    # The sections that remain are exactly the default render minus the Requirements section.
    full = plans.render_plan(_stored(), req)
    head, rest = full.split("## Requirements", 1)
    assert doc == head + "## " + rest.split("\n## ", 1)[1]


def test_render_plan_default_still_includes_requirements() -> None:
    assert plans.render_plan(_stored()) == plans.render_plan(_stored(), None)
    assert plans.render_plan(_stored(), include_requirements=True) == plans.render_plan(_stored())
    assert "## Requirements" in plans.render_plan(_stored())
