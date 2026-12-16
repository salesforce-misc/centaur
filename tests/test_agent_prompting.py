"""The shared prompt-assembly helpers (``centaur.agents.prompting``) and every builder's layout.

Every agent's system prompt (pydantic-ai ``instructions=``, pinned, never compacted) opens with a
``<role>`` section, then the staff-engineer sections chosen by the agent's nature, then its body and
any run-stable pinned context. There is deliberately no outer ``<prompt>`` wrapper (Coder and
RepoContext append their own text to the system prompt).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings

pytestmark = pytest.mark.filterwarnings("ignore:Using in-memory token storage")

_STAFF_TAGS = ("staff_mode", "simplicity", "surgical", "dry")


def _prompting() -> Any:
    # Imported per test so a missing module fails each test, not collection.
    from centaur.agents import prompting

    return prompting


def _instructions(agent: Any) -> list[str]:
    """The static instruction entries (system prompt), in order, unwrapped to their raw text."""
    out: list[str] = []
    for si in agent._instructions:
        text = getattr(si, "instruction", si)
        if isinstance(text, str):
            out.append(text)
    return out


# --- helpers


def test_fence_wraps_a_non_empty_body() -> None:
    p = _prompting()
    assert p.fence("task", "do the thing") == "<task>\ndo the thing\n</task>"


@pytest.mark.parametrize("body", ["", "   ", "\n\n"])
def test_fence_returns_empty_for_a_blank_body(body: str) -> None:
    assert _prompting().fence("task", body) == ""


def test_fence_keeps_literal_braces_verbatim() -> None:
    body = "build: { image: foo } env ${X} and {curly} {{double}}"
    out = _prompting().fence("repo_guide", body)
    assert body in out
    assert out.startswith("<repo_guide>") and out.endswith("</repo_guide>")


def _tags(entries: list[str]) -> list[str]:
    return [e.split(">", 1)[0].lstrip("<") for e in entries]


def test_staff_sections_author_are_the_four_authoring_sections() -> None:
    p = _prompting()
    author = p.staff_sections("author")
    assert _tags(author) == list(_STAFF_TAGS)
    for entry, tag in zip(author, _STAFF_TAGS, strict=True):
        assert entry.startswith(f"<{tag}>\n") and entry.endswith(f"</{tag}>")


def test_staff_sections_reviewer_are_the_review_lens_forms() -> None:
    p = _prompting()
    author = p.staff_sections("author")
    reviewer = p.staff_sections("reviewer")
    assert _tags(reviewer) == list(_STAFF_TAGS)
    # staff_mode is the same core for both; the other three are reframed as review lenses.
    assert reviewer[0] == author[0]
    for a, r in zip(author[1:], reviewer[1:], strict=True):
        assert a != r
    lens = "\n".join(reviewer[1:]).lower()
    assert "correctness" in lens
    assert "scope" in lens
    assert "nitpick" in lens


def test_staff_sections_core_is_only_staff_mode() -> None:
    p = _prompting()
    core = p.staff_sections("core")
    assert _tags(core) == ["staff_mode"]
    assert core[0] == p.staff_sections("author")[0]


def test_testing_section_author_voice_limits_tests_to_behaviour_changes() -> None:
    p = _prompting()
    section = p.testing_section("author")
    assert section.startswith("<testing>\n") and section.endswith("</testing>")
    body = section.lower()
    assert "new behaviour" in body and "changes existing" in body
    assert "no tests is a valid" in body
    assert "removed" in body and "meaningful" in body


def test_testing_section_reviewer_voice_does_not_request_tests_for_removals() -> None:
    p = _prompting()
    section = p.testing_section("reviewer")
    assert section.startswith("<testing>\n") and section.endswith("</testing>")
    assert section != p.testing_section("author")
    body = section.lower()
    assert "removes code" in body and "do not request them" in body
    assert "not\nweakening" in body or "not weakening" in body


def test_tool_less_sandbox_note_states_no_filesystem_network_or_tools() -> None:
    note = _prompting().TOOL_LESS_SANDBOX_NOTE.lower()
    assert "sandbox" in note
    assert "filesystem" in note
    assert "network" in note
    assert "model provider" in note
    assert "no tools" in note


def test_sandbox_section_fences_the_payload_protocol_or_is_empty() -> None:
    p = _prompting()
    protocol = "Sandbox protocol. Network egress is limited to: gw.example."
    assert p.sandbox_section({"sandbox_protocol": protocol}) == p.fence("sandbox", protocol)
    assert p.sandbox_section({}) == ""
    assert p.sandbox_section({"sandbox_protocol": ""}) == ""


def test_task_section_renders_only_the_fields_that_are_set() -> None:
    p = _prompting()
    full = p.task_section(
        task_id="task-1",
        target_repo="git@github.com:acme/foo.git",
        target_branch="release",
        base_sha="0123abcd",
    )
    assert full.startswith("<task>") and full.endswith("</task>")
    assert "Task id: task-1" in full
    for value in ("task-1", "git@github.com:acme/foo.git", "release", "0123abcd"):
        assert value in full
    bare = p.task_section(task_id="task-1", target_repo="git@github.com:acme/foo.git")
    assert "task-1" in bare and "git@github.com:acme/foo.git" in bare
    assert "base" not in bare.lower()
    assert "branch" not in bare.lower()


def test_requirements_section_is_authoritative_and_fenced() -> None:
    p = _prompting()
    text = "Description:\nMake it spin.\n\nAcceptance criteria:\n- AC-1: it spins"
    out = p.requirements_section(text)
    assert out.startswith("<requirements>") and out.rstrip().endswith("</requirements>")
    assert text in out
    assert "authoritative" in out.lower()
    assert p.requirements_section("") == ""


def test_plan_and_repo_guide_sections_fence_verbatim() -> None:
    p = _prompting()
    plan = p.plan_section("# Widget\n\n## Details\n\nuse {braces}")
    assert plan.startswith("<plan>") and plan.endswith("</plan>")
    assert "# Widget\n\n## Details\n\nuse {braces}" in plan
    guide = p.repo_guide_section("python via uv\n- [test] unit: `pytest` {x}")
    assert guide.startswith("<repo_guide>") and guide.endswith("</repo_guide>")
    assert "python via uv\n- [test] unit: `pytest` {x}" in guide


def test_user_prompt_is_instructions_plus_steering_plus_named_fences() -> None:
    p = _prompting()
    out = p.user_prompt("Do the thing.", steering=["first note", "second note"], story="S-BODY")
    assert out.startswith("<instructions>\nDo the thing.")
    assert "<steering>" in out and "</steering>" in out
    steering = out.split("<steering>", 1)[1].split("</steering>", 1)[0]
    assert "first note" in steering and "second note" in steering
    assert "<story>\nS-BODY\n</story>" in out


def test_user_prompt_omits_empty_steering() -> None:
    p = _prompting()
    out = p.user_prompt("Do the thing.")
    assert out.startswith("<instructions>")
    assert "<steering>" not in out
    assert "<steering>" not in p.user_prompt("Do the thing.", steering=["", "  "])


# --- every builder: <role> opener, staff sections by agent nature

_COMMON: dict[str, Any] = {
    "model": TestModel(),
    "settings": ModelSettings(),
    "request_limit": 50,
    "soft_request_limit": 40,
    "warning_start": 30,
    "tool_retries": 3,
    "loop_window": 10,
    "loop_repeated_call_threshold": 5,
    "loop_repeated_result_threshold": 3,
    "instrument": None,
}

# The judge resolves the same fields as every other agent (fallback 10/8 with warnings from 6).
_JUDGE: dict[str, Any] = {
    **_COMMON,
    "request_limit": 10,
    "soft_request_limit": 8,
    "warning_start": 6,
    "tool_retries": 4,
}


def _target(tmp_path: Path) -> Path:
    repo = tmp_path / "target"
    repo.mkdir(exist_ok=True)
    (repo / ".git").mkdir(exist_ok=True)
    return repo


def _build(name: str, tmp_path: Path) -> Any:
    if name in ("planner", "plan_reviewer"):
        from centaur.agents.planner.agent import build_plan_reviewer, build_planner

        builder = build_planner if name == "planner" else build_plan_reviewer
        return builder(
            target_worktree=_target(tmp_path),
            **_COMMON,
        )
    if name in ("discoverer", "warmer", "test_author", "implementer"):
        from centaur.agents.implement import agent as impl

        builder = getattr(impl, f"build_{name}")
        return builder(worktree=tmp_path, shell_env={}, **_COMMON)
    if name == "implement_reviewer":
        from centaur.agents.implement.agent import build_reviewer

        return build_reviewer(worktree=tmp_path, shell_env={}, **_COMMON)
    if name == "verifier":
        from centaur.agents.verify.agent import build_verifier

        return build_verifier(worktree=tmp_path, shell_env={}, **_COMMON)
    assert name == "reflect_judge"
    from centaur.agents.reflect.agent import build_judge

    return build_judge(**_JUDGE)


_KINDS: dict[str, str] = {
    "planner": "author",
    "test_author": "author",
    "implementer": "author",
    "plan_reviewer": "reviewer",
    "implement_reviewer": "reviewer",
    "verifier": "reviewer",
    "discoverer": "core",
    "warmer": "core",
    "reflect_judge": "core",
}


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_every_builder_opens_with_role(name: str, tmp_path: Path) -> None:
    instrs = _instructions(_build(name, tmp_path))
    assert instrs, name
    assert instrs[0].startswith("<role>"), (name, instrs[0][:80])
    assert "</role>" in "\n".join(instrs), name


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_every_builder_carries_the_staff_sections_for_its_nature(name: str, tmp_path: Path) -> None:
    p = _prompting()
    text = "\n".join(_instructions(_build(name, tmp_path)))
    kind = _KINDS[name]
    for entry in p.staff_sections(kind):
        assert entry in text, (name, kind, entry[:40])
    # role comes before the staff sections.
    assert text.index("<role>") < text.index("<staff_mode>"), name
    if kind == "reviewer":
        # Lens forms, not the authoring voice.
        for entry in p.staff_sections("author")[1:]:
            assert entry not in text, (name, entry[:40])
    if kind == "author":
        for entry in p.staff_sections("reviewer")[1:]:
            assert entry not in text, (name, entry[:40])
    if kind == "core":
        for tag in ("simplicity", "surgical", "dry"):
            assert f"<{tag}>" not in text, (name, tag)


# Agents that plan, write or judge tests carry the <testing> policy in their voice; the rest don't.
_TESTING: dict[str, str | None] = {
    "planner": "author",
    "test_author": "author",
    "implementer": "author",
    "plan_reviewer": "reviewer",
    "implement_reviewer": "reviewer",
    "verifier": None,
    "discoverer": None,
    "warmer": None,
    "reflect_judge": None,
}


@pytest.mark.parametrize("name", sorted(_TESTING))
def test_builders_carry_the_testing_policy_for_their_role(name: str, tmp_path: Path) -> None:
    p = _prompting()
    instrs = _instructions(_build(name, tmp_path))
    voice = _TESTING[name]
    if voice is None:
        assert not any(e.startswith("<testing>") for e in instrs), name
        return
    assert p.testing_section(voice) in instrs, (name, voice)
    other = "reviewer" if voice == "author" else "author"
    assert p.testing_section(other) not in instrs, name


@pytest.mark.parametrize("name", ["reflect_judge"])
def test_tool_less_judges_pin_the_tool_less_sandbox_note(name: str, tmp_path: Path) -> None:
    p = _prompting()
    text = "\n".join(_instructions(_build(name, tmp_path)))
    assert p.fence("sandbox", p.TOOL_LESS_SANDBOX_NOTE) in text, name


def test_plan_reviewer_expects_the_plan_under_review_as_markdown(tmp_path: Path) -> None:
    text = "\n".join(_instructions(_build("plan_reviewer", tmp_path)))
    assert "<plan_under_review>" in text
    assert "markdown" in text.lower()


# --- builders take pinned sections, appended verbatim after the base


def _pinned() -> list[str]:
    p = _prompting()
    return [
        p.fence("sandbox", "SANDBOX-PROTO"),
        p.task_section(task_id="task-9", target_repo="git@github.com:acme/foo.git"),
        p.requirements_section("Acceptance criteria:\n- AC-1: it works"),
        p.plan_section("# Plan {with braces}"),
        p.repo_guide_section("guide { image: foo } {curly}"),
    ]


@pytest.mark.parametrize("name", ["test_author", "implementer", "discoverer", "warmer"])
def test_coder_builders_append_pinned_sections_verbatim_in_order(name: str, tmp_path: Path) -> None:
    from centaur.agents.implement import agent as impl

    pinned = _pinned()
    agent = getattr(impl, f"build_{name}")(
        worktree=tmp_path, shell_env={}, pinned=pinned, **_COMMON
    )
    instrs = _instructions(agent)
    assert instrs[-len(pinned) :] == pinned, name
    assert instrs[0].startswith("<role>")


def test_implement_reviewer_accepts_pinned_sections(tmp_path: Path) -> None:
    from centaur.agents.implement.agent import build_reviewer

    pinned = _pinned()[:4]
    agent = build_reviewer(worktree=tmp_path, shell_env={}, pinned=pinned, **_COMMON)
    assert _instructions(agent)[-len(pinned) :] == pinned


def test_verifier_accepts_pinned_sections(tmp_path: Path) -> None:
    from centaur.agents.verify.agent import build_verifier

    pinned = _pinned()
    agent = build_verifier(worktree=tmp_path, shell_env={}, pinned=pinned, **_COMMON)
    assert _instructions(agent)[-len(pinned) :] == pinned


@pytest.mark.parametrize("name", ["planner", "plan_reviewer"])
def test_planner_builders_accept_pinned_sections(name: str, tmp_path: Path) -> None:
    from centaur.agents.planner.agent import build_plan_reviewer, build_planner

    builder = build_planner if name == "planner" else build_plan_reviewer
    pinned = _pinned()[:3]
    agent = builder(
        target_worktree=_target(tmp_path),
        pinned=pinned,
        **_COMMON,
    )
    instrs = _instructions(agent)
    assert instrs[-len(pinned) :] == pinned
    assert instrs[0].startswith("<role>")


# --- <budget>: every agent's system prompt states its actual resolved numbers


def test_budget_section_renders_every_number_in_a_budget_fence() -> None:
    p = _prompting()
    out = p.budget_section(
        request_limit=60, warning_start=36, soft_request_limit=48, tool_retries=4
    )
    assert out.startswith("<budget>") and out.endswith("</budget>")
    for number in ("60", "36", "48", "4"):
        assert number in out, number
    lower = out.lower()
    assert "request" in lower
    assert "withdrawn" in lower
    assert "retr" in lower  # the tool-retry cap and what it means
    assert "remaining" in lower  # the "N/M requests used; K remaining" warnings


def _budget_of(name: str, tmp_path: Path) -> str:
    text = "\n".join(_instructions(_build(name, tmp_path)))
    assert text.count("<budget>") == 1, name
    return text.split("<budget>", 1)[1].split("</budget>", 1)[0]


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_every_builder_carries_one_budget_section_with_its_numbers(
    name: str, tmp_path: Path
) -> None:
    p = _prompting()
    kw = _JUDGE if name == "reflect_judge" else _COMMON
    expected = p.budget_section(
        request_limit=kw["request_limit"],
        warning_start=kw["warning_start"],
        soft_request_limit=kw["soft_request_limit"],
        tool_retries=kw["tool_retries"],
    )
    text = "\n".join(_instructions(_build(name, tmp_path)))
    assert expected in text, name
    assert text.count("<budget>") == 1, name
    # Layout: after the role/staff sections, before any pinned context.
    assert text.index("<role>") < text.index("<budget>"), name


def test_judge_budget_section_shows_ten_and_eight(tmp_path: Path) -> None:
    budget = _budget_of("reflect_judge", tmp_path)
    assert "10" in budget and "8" in budget


@pytest.mark.parametrize("name", ["test_author", "implementer", "discoverer", "warmer"])
def test_budget_section_precedes_the_pinned_sections(name: str, tmp_path: Path) -> None:
    from centaur.agents.implement import agent as impl

    pinned = _pinned()
    agent = getattr(impl, f"build_{name}")(
        worktree=tmp_path, shell_env={}, pinned=pinned, **_COMMON
    )
    instrs = _instructions(agent)
    assert instrs[-len(pinned) :] == pinned
    head = "\n".join(instrs[: -len(pinned)])
    assert "<budget>" in head
