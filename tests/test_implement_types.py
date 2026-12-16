from __future__ import annotations

from centaur.agents.implement.types import CheckTarget, RepoGuide, WriteTestsResult
from centaur.plans import PlanContent


def test_plan_content_tdd_fields_default_backward_compatibly() -> None:
    # The testability decision lives on PlanContent now. An older plan payload (no TDD fields) still
    # validates: tests default to NOT required ("no tests" is the baseline a plan opts out of).
    plan = PlanContent.model_validate(
        {"title": "x", "executive_summary": "y", "details": "d", "acceptance_criteria": ["b"]}
    )
    assert plan.tests_required is False
    assert plan.test_plan == []


def test_plan_content_round_trips_tdd_fields() -> None:
    plan = PlanContent(
        title="x",
        executive_summary="y",
        details="d",
        tests_required=True,
        test_plan=["case 1"],
    )
    again = PlanContent.model_validate(plan.model_dump())
    assert again.tests_required is True
    assert again.test_plan == ["case 1"]


def test_repo_guide_defaults_are_proceed_soft() -> None:
    # Discovery is proceed-soft: an empty guide validates (no verified targets is not an error).
    guide = RepoGuide.model_validate({})
    assert guide.targets == []
    assert guide.summary == ""


def test_repo_guide_round_trips_path_scoped_targets() -> None:
    guide = RepoGuide(
        summary="fe + be monorepo",
        targets=[
            CheckTarget(name="be unit", kind="test", command="pytest", paths=["api/**"]),
            CheckTarget(name="web e2e", kind="integration", command="npm test", paths=["web/**"]),
        ],
        conventions="ruff + prettier",
    )
    again = RepoGuide.model_validate(guide.model_dump())
    assert [t.name for t in again.targets] == ["be unit", "web e2e"]
    assert again.targets[0].paths == ["api/**"]
    assert again.targets[1].kind == "integration"


def test_write_tests_result_defaults_are_proceed_soft() -> None:
    # A minimal result (just the required summary) defaults to the proceed-soft shape: tests did NOT
    # fail-as-expected unless explicitly set, and nothing is a hard error.
    result = WriteTestsResult.model_validate({"summary": "wrote tests"})
    assert result.tests_fail_as_expected is False
    assert result.test_files == []
    assert result.tests_added == []
    assert result.test_command == ""
