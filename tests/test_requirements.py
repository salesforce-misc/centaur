"""Tests for the shared requirements types (``src/centaur/requirements.py``).

The requirements row (description + ordered typed acceptance criteria) is the authoritative rubric
for plan/implement/verify. Names are deterministic ``AC-N`` assigned by position — never by a model
— and are stable: an unchanged description keeps its name, a new one appends ``AC-(max+1)``, and
names are never renumbered or reused.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError


def _r() -> Any:
    # Imported lazily so a missing module fails each test, not collection.
    import importlib

    return importlib.import_module("centaur.requirements")


def _names(items: list[Any]) -> list[str]:
    return [c.name for c in items]


def test_assign_names_numbers_fresh_descriptions_in_order() -> None:
    out = _r().assign_names(["first", "second", "third"])
    assert _names(out) == ["AC-1", "AC-2", "AC-3"]
    assert [c.description for c in out] == ["first", "second", "third"]
    assert all(isinstance(c, _r().AcceptanceCriterion) for c in out)


def test_assign_names_keeps_existing_names_and_appends_next() -> None:
    existing = _r().assign_names(["a", "b"])
    out = _r().assign_names(["a", "b", "c"], existing)
    assert [(c.name, c.description) for c in out] == [("AC-1", "a"), ("AC-2", "b"), ("AC-3", "c")]


def test_assign_names_matches_on_stripped_description_and_follows_input_order() -> None:
    existing = [
        _r().AcceptanceCriterion(name="AC-1", description="alpha"),
        _r().AcceptanceCriterion(name="AC-2", description="beta"),
    ]
    out = _r().assign_names(["  beta ", "alpha"], existing)
    assert [(c.name, c.description) for c in out] == [("AC-2", "beta"), ("AC-1", "alpha")]


def test_assign_names_never_reuses_a_dropped_name() -> None:
    existing = [
        _r().AcceptanceCriterion(name="AC-1", description="a"),
        _r().AcceptanceCriterion(name="AC-2", description="b"),
        _r().AcceptanceCriterion(name="AC-3", description="c"),
    ]
    # AC-3 is dropped and a new criterion is added: the new one is AC-4, never AC-3.
    out = _r().assign_names(["a", "b", "d"], existing)
    assert _names(out) == ["AC-1", "AC-2", "AC-4"]


def test_assign_names_floor_prevents_reusing_a_number_dropped_from_the_list() -> None:
    # The drop-then-readd-through-upsert case: after [a,b] then [a], the stored list is just
    # [AC-1:a] and b's number (2) is GONE from it. A later [a, c] must NOT reclaim AC-2 for c. The
    # durable high-water floor carries the retired number though it is absent from ``existing``.
    surviving = [_r().AcceptanceCriterion(name="AC-1", description="a")]
    out = _r().assign_names(["a", "c"], surviving, floor=2)
    assert _names(out) == ["AC-1", "AC-3"]  # c is AC-3, never the retired AC-2


def test_high_water_is_the_max_of_stored_mark_and_live_numbers() -> None:
    req = _r().Requirements(
        task_id="task-1",
        acceptance_criteria=[_r().AcceptanceCriterion(name="AC-1", description="a")],
        max_ac=5,
    )
    assert req.high_water == 5  # the stored mark dominates a smaller live max
    req2 = _r().Requirements(
        task_id="task-1",
        acceptance_criteria=[_r().AcceptanceCriterion(name="AC-7", description="a")],
        max_ac=5,
    )
    assert req2.high_water == 7  # a larger live number dominates the stored mark


def test_assign_names_edited_description_gets_a_new_name_and_never_renumbers() -> None:
    existing = [
        _r().AcceptanceCriterion(name="AC-1", description="a"),
        _r().AcceptanceCriterion(name="AC-2", description="b"),
    ]
    out = _r().assign_names(["a-edited", "b"], existing)
    assert [(c.name, c.description) for c in out] == [("AC-3", "a-edited"), ("AC-2", "b")]


def test_normalize_inputs_accepts_strings_dicts_and_models_stripping_blanks() -> None:
    out = _r().normalize_inputs(
        [
            "  plain string  ",
            {"description": " from dict "},
            _r().AcceptanceCriterionInput(description="from model"),
            "   ",
            "",
            {"description": "  "},
        ]
    )
    assert out == ["plain string", "from dict", "from model"]


def test_acceptance_criterion_input_requires_a_description() -> None:
    with pytest.raises(ValidationError):
        _r().AcceptanceCriterionInput(description="")


def test_acceptance_criterion_is_frozen() -> None:
    ac = _r().AcceptanceCriterion(name="AC-1", description="x")
    with pytest.raises(ValidationError):
        ac.name = "AC-2"


def test_has_acceptance_criteria_false_for_description_only_row() -> None:
    req = _r().Requirements(task_id="task-1", description="just prose", acceptance_criteria=[])
    assert _r().has_acceptance_criteria(req) is False
    with_ac = req.model_copy(update={"acceptance_criteria": _r().assign_names(["works"])})
    assert _r().has_acceptance_criteria(with_ac) is True


def test_render_requirements_markdown_lists_named_bullets() -> None:
    req = _r().Requirements(
        task_id="task-1",
        description="Make the widget spin.",
        acceptance_criteria=_r().assign_names(["it spins", "it stops"]),
    )
    md = _r().render_requirements_markdown(req)
    assert "Make the widget spin." in md
    assert "- **AC-1**: it spins" in md
    assert "- **AC-2**: it stops" in md


def test_render_requirements_prompt_carries_names_and_descriptions() -> None:
    req = _r().Requirements(
        task_id="task-1",
        description="Make the widget spin.",
        acceptance_criteria=_r().assign_names(["it spins", "it stops"]),
    )
    text = _r().render_requirements_prompt(req)
    assert "Make the widget spin." in text
    assert "AC-1" in text and "it spins" in text
    assert "AC-2" in text and "it stops" in text


def test_module_has_no_state_or_plans_imports() -> None:
    import inspect

    source = inspect.getsource(_r())
    for forbidden in ("centaur.state", "centaur.plans"):
        assert forbidden not in source
    assert "from centaur import state" not in source
    assert "from centaur import plans" not in source


def _three() -> list[Any]:
    return [
        _r().AcceptanceCriterion(name="AC-1", description="a"),
        _r().AcceptanceCriterion(name="AC-2", description="b"),
        _r().AcceptanceCriterion(name="AC-3", description="c"),
    ]


def test_drop_criteria_removes_named_and_keeps_order_and_names() -> None:
    out = _r().drop_criteria(_three(), ["AC-2"])
    assert [(c.name, c.description) for c in out] == [("AC-1", "a"), ("AC-3", "c")]
    out = _r().drop_criteria(_three(), [" AC-3 ", "AC-1"])
    assert [(c.name, c.description) for c in out] == [("AC-2", "b")]


def test_drop_criteria_accepts_duplicate_names() -> None:
    out = _r().drop_criteria(_three(), ["AC-1", "AC-1"])
    assert _names(out) == ["AC-2", "AC-3"]


def test_drop_criteria_empty_names_is_a_no_op() -> None:
    assert _names(_r().drop_criteria(_three(), [])) == ["AC-1", "AC-2", "AC-3"]


@pytest.mark.parametrize("bad", ["AC-9", "foo", "ac-1", "AC-", ""])
def test_drop_criteria_rejects_unknown_or_malformed_names(bad: str) -> None:
    with pytest.raises(ValueError):
        _r().drop_criteria(_three(), [bad])
