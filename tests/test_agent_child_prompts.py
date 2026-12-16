"""Where each agent child places its context: pinned system sections vs the compactable user prompt.

pydantic-ai pins ``Agent(instructions=...)`` as the system prompt (never compacted) while the
``agent.run(prompt)`` user prompt can be compacted mid-run. So run-stable context (the sandbox
protocol, ``<task>``, the authoritative ``<requirements>``, the ``<plan>``, the ``<repo_guide>``)
must land in the SYSTEM instructions, and the user prompt reduces to ``<instructions>`` plus
volatile ``<steering>`` (and ``<plan_under_review>`` / ``<story>`` / ``<transcript>``).

Each test drives a child's real ``_run()`` end to end: the agent builder is wrapped so the REAL
agent is constructed (its instruction entries captured as the system prompt), then swapped for a
fake whose ``run`` records the user prompt. No model, network or sandbox is touched.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from centaur.agents.prompting import TOOL_LESS_SANDBOX_NOTE, fence

PROTOCOL = "Sandbox protocol. Network egress is limited to: gw.example. PROTO-MARK"
AC_LINE = "AC-1: the widget spins exactly once"
REQUIREMENTS = f"Description:\nMake the widget spin.\n\nAcceptance criteria:\n- {AC_LINE}"
PLAN_MD = "# Spin the widget\n\n## Details\n\nTouch widget.py only. PLAN-MARK"
BASE_SHA = "0123456789abcdef0123456789abcdef01234567"
REPO = "git@github.com:acme/widget.git"
GUIDE = {
    "summary": "python via uv GUIDE-MARK",
    "targets": [{"kind": "test", "name": "unit", "command": "uv run pytest -q", "paths": []}],
    "conventions": "",
}
# A complete payload model block: the children read every budget key strictly (no fallback).
MODEL = {
    "model_id": "claude-opus-5-5",
    "backend": "gateway",
    "request_limit": 20,
    "soft_request_limit": 16,
    "warning_start": 12,
    "tool_retries": 4,
    "timeout_seconds": 600.0,
    "loop_window": 10,
    "loop_repeated_call_threshold": 5,
    "loop_repeated_result_threshold": 3,
    "model_attempts": 4,
    "model_backoff_seconds": 2.0,
}


def _instructions(agent: Any) -> list[str]:
    out: list[str] = []
    for si in agent._instructions:
        text = getattr(si, "instruction", si)
        if isinstance(text, str):
            out.append(text)
    return out


class _FakeAgent:
    def __init__(self, captured: dict[str, Any]) -> None:
        self._captured = captured

    async def run(self, prompt: str, **_: Any) -> Any:
        self._captured["prompt"] = prompt
        return SimpleNamespace(
            output=SimpleNamespace(model_dump=lambda: {}),
            usage=lambda: None,
            all_messages_json=lambda: b"[]",
        )


def _capture(monkeypatch: pytest.MonkeyPatch, module: Any, *names: str) -> dict[str, Any]:
    """Wrap ``module.<name>``: build the real agent, record its system text, return a fake."""
    captured: dict[str, Any] = {}
    for name in names:
        real = getattr(module, name)

        def _wrapped(*args: Any, _real: Any = real, _name: str = name, **kwargs: Any) -> Any:
            agent = _real(*args, **kwargs)
            captured["builder"] = _name
            captured["system"] = "\n\n".join(_instructions(agent))
            return _FakeAgent(captured)

        monkeypatch.setattr(module, name, _wrapped)
    return captured


@pytest.fixture
def turn_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").mkdir()
    monkeypatch.setenv("CENTAUR_MODEL_BASE_URL", "https://gateway.example")
    monkeypatch.setenv("CENTAUR_MODEL_KEY", "sk-test")
    monkeypatch.delenv("CENTAUR_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("CENTAUR_TURN_METRICS", raising=False)
    monkeypatch.delenv("CENTAUR_TURN_PROGRESS", raising=False)
    monkeypatch.setenv("CENTAUR_TARGET_WORKTREE", str(worktree))
    monkeypatch.setenv("CENTAUR_TURN_INPUT", str(tmp_path / "input.json"))
    monkeypatch.setenv("CENTAUR_TURN_RESULT", str(tmp_path / "result.json"))
    return tmp_path


def _write_job(tmp_path: Path, job: dict[str, Any]) -> None:
    (tmp_path / "input.json").write_text(json.dumps(job), encoding="utf-8")


def _section(text: str, tag: str) -> str:
    assert f"<{tag}>" in text, f"missing <{tag}> in:\n{text}"
    return text.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]


def _assert_user_prompt_is_volatile_only(prompt: str) -> None:
    assert prompt.lstrip().startswith("<instructions>"), prompt[:120]
    assert "PROTO-MARK" not in prompt
    assert "Sandbox protocol." not in prompt
    assert "<sandbox>" not in prompt
    assert "<requirements>" not in prompt and "<task>" not in prompt


# --- planner


def _planner_job(mode: str, **extra: Any) -> dict[str, Any]:
    return {
        "mode": mode,
        "task_id": "task-42",
        "target_repo": REPO,
        "target_branch": "release-1",
        "sandbox_protocol": PROTOCOL,
        "requirements": REQUIREMENTS,
        "context": "",
        "model": MODEL,
        **extra,
    }


async def _run_planner(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch, job: dict[str, Any]
) -> dict[str, Any]:
    import centaur.agents.planner.child as child

    captured = _capture(monkeypatch, child, "build_planner", "build_plan_reviewer")
    _write_job(turn_env, job)
    assert await child._run() == 0
    return captured


@pytest.mark.parametrize(
    ("mode", "extra"),
    [
        ("draft", {"context": "focus on HINT-MARK"}),
        ("revise", {"context": "FEEDBACK-MARK: tighten step 2", "current_plan": PLAN_MD}),
        ("review", {"context": "focus on HINT-MARK", "current_plan": PLAN_MD}),
    ],
)
async def test_planner_child_pins_sandbox_task_and_requirements_in_system(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch, mode: str, extra: dict[str, Any]
) -> None:
    captured = await _run_planner(turn_env, monkeypatch, _planner_job(mode, **extra))
    system = captured["system"]
    assert PROTOCOL in _section(system, "sandbox")
    task = _section(system, "task")
    assert "Task id: task-42" in task and REPO in task and "release-1" in task
    assert AC_LINE in _section(system, "requirements")
    # The order of pinned context: sandbox, then task, then requirements.
    assert system.index("<sandbox>") < system.index("<task>") < system.index("<requirements>")

    prompt = captured["prompt"]
    _assert_user_prompt_is_volatile_only(prompt)
    assert AC_LINE not in prompt
    assert "Make the widget spin." not in prompt


async def test_planner_child_draft_hints_ride_in_steering(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _planner_job("draft", context="focus on HINT-MARK")
    prompt = (await _run_planner(turn_env, monkeypatch, job))["prompt"]
    assert "task-42" in _section(prompt, "instructions")
    assert "HINT-MARK" in _section(prompt, "steering")


async def test_planner_child_revise_puts_feedback_in_steering_and_plan_under_review(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _planner_job("revise", context="FEEDBACK-MARK: tighten", current_plan=PLAN_MD)
    captured = await _run_planner(turn_env, monkeypatch, job)
    assert captured["builder"] == "build_planner"
    prompt = captured["prompt"]
    assert "FEEDBACK-MARK" in _section(prompt, "steering")
    assert "PLAN-MARK" in _section(prompt, "plan_under_review")
    assert "PLAN-MARK" not in captured["system"]


async def test_planner_child_review_puts_the_plan_under_review(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _planner_job("review", context="focus on HINT-MARK", current_plan=PLAN_MD)
    captured = await _run_planner(turn_env, monkeypatch, job)
    assert captured["builder"] == "build_plan_reviewer"
    prompt = captured["prompt"]
    assert "PLAN-MARK" in _section(prompt, "plan_under_review")
    assert "HINT-MARK" in _section(prompt, "steering")


# --- implement


def _implement_job(stage: str, **extra: Any) -> dict[str, Any]:
    return {
        "stage": stage,
        "task_id": "task-42",
        "target_repo": REPO,
        "sandbox_protocol": PROTOCOL,
        "base_sha": BASE_SHA,
        "requirements": REQUIREMENTS,
        "plan_markdown": PLAN_MD,
        "repo_guide": GUIDE,
        "test_command": "uv run pytest -q",
        "model": MODEL,
        **extra,
    }


async def _run_implement(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch, job: dict[str, Any]
) -> dict[str, Any]:
    import centaur.agents.implement.child as child

    captured = _capture(
        monkeypatch,
        child,
        "build_discoverer",
        "build_warmer",
        "build_test_author",
        "build_implementer",
        "build_reviewer",
    )
    _write_job(turn_env, job)
    assert await child._run() == 0
    return captured


@pytest.mark.parametrize("stage", ["test_author", "implementer", "reviewer"])
async def test_implement_child_pins_context_in_system(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    captured = await _run_implement(turn_env, monkeypatch, _implement_job(stage))
    system = captured["system"]
    assert PROTOCOL in _section(system, "sandbox")
    task = _section(system, "task")
    assert "Task id: task-42" in task and REPO in task and BASE_SHA in task
    assert AC_LINE in _section(system, "requirements")
    plan = _section(system, "plan")
    assert "# Spin the widget" in plan and "PLAN-MARK" in plan
    if stage in ("test_author", "implementer"):
        assert "GUIDE-MARK" in _section(system, "repo_guide")

    prompt = captured["prompt"]
    _assert_user_prompt_is_volatile_only(prompt)
    assert AC_LINE not in prompt
    assert "PLAN-MARK" not in prompt
    assert "<plan>" not in prompt


@pytest.mark.parametrize("stage", ["test_author", "implementer"])
async def test_implement_child_review_feedback_rides_in_steering(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    job = _implement_job(stage, review_feedback="FEEDBACK-MARK fix the off-by-one")
    prompt = (await _run_implement(turn_env, monkeypatch, job))["prompt"]
    assert "FEEDBACK-MARK" in _section(prompt, "steering")
    assert "FEEDBACK-MARK" not in _section(prompt, "instructions")


async def test_implement_child_implementer_steering_carries_context_and_tests_note(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _implement_job(
        "implementer",
        context="CONTEXT-MARK prefer the existing helper",
        tests_authored=True,
        test_files=["tests/test_widget.py"],
    )
    prompt = (await _run_implement(turn_env, monkeypatch, job))["prompt"]
    steering = _section(prompt, "steering")
    assert "CONTEXT-MARK" in steering
    assert "tests/test_widget.py" in steering
    assert "uv run pytest -q" in steering


async def test_implement_child_reviewer_steering_carries_summary_and_tdd_note(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _implement_job(
        "reviewer", implement_summary="SUMMARY-MARK changed widget.py", tests_authored=True
    )
    prompt = (await _run_implement(turn_env, monkeypatch, job))["prompt"]
    steering = _section(prompt, "steering")
    assert "SUMMARY-MARK" in steering
    assert "TESTS WERE AUTHORED SEPARATELY" in steering.upper()
    assert "git diff" in _section(prompt, "instructions")


async def test_implement_child_discover_pins_task_and_steers_with_plan_summary(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _implement_job("discoverer", plan_summary="SUMMARY-MARK spin the widget")
    captured = await _run_implement(turn_env, monkeypatch, job)
    assert captured["builder"] == "build_discoverer"
    assert REPO in _section(captured["system"], "task")
    assert PROTOCOL in _section(captured["system"], "sandbox")
    prompt = captured["prompt"]
    _assert_user_prompt_is_volatile_only(prompt)
    assert "SUMMARY-MARK" in _section(prompt, "steering")


async def test_implement_child_warmup_pins_task_and_repo_guide(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _implement_job("discoverer", warmup_only=True)
    captured = await _run_implement(turn_env, monkeypatch, job)
    assert captured["builder"] == "build_warmer"
    system = captured["system"]
    assert REPO in _section(system, "task")
    assert "GUIDE-MARK" in _section(system, "repo_guide")
    _assert_user_prompt_is_volatile_only(captured["prompt"])


# --- verify


async def test_verify_child_pins_requirements_and_keeps_the_ac_echo_in_the_task(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import centaur.agents.verify.child as child

    captured = _capture(monkeypatch, child, "build_verifier")
    _write_job(
        turn_env,
        {
            "task_id": "task-42",
            "target_repo": REPO,
            "sandbox_protocol": PROTOCOL,
            "base_sha": BASE_SHA,
            "requirements": REQUIREMENTS,
            "criteria": [{"name": "AC-1", "description": "the widget spins exactly once"}],
            "repo_guide": GUIDE,
            "context": "HINT-MARK look at the spin loop",
            "model": MODEL,
        },
    )
    assert await child._run() == 0
    system = captured["system"]
    assert PROTOCOL in _section(system, "sandbox")
    task = _section(system, "task")
    assert "Task id: task-42" in task and BASE_SHA in task
    assert "Make the widget spin." in _section(system, "requirements")
    assert "GUIDE-MARK" in _section(system, "repo_guide")

    prompt = captured["prompt"]
    _assert_user_prompt_is_volatile_only(prompt)
    assert "AC-1: the widget spins exactly once" in _section(prompt, "instructions")
    assert "HINT-MARK" in _section(prompt, "steering")
    assert "Make the widget spin." not in prompt


# --- reflect (tool-less judge)


async def test_reflect_child_puts_transcript_under_its_fence_and_drops_sandbox_text(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import centaur.agents.reflect.child as child

    captured = _capture(monkeypatch, child, "build_judge")
    _write_job(
        turn_env,
        {
            "turn_uuid": "turn-1",
            "tool": "centaur_implement",
            "stage": "implementer",
            "rubric": "RUBRIC-MARK",
            "mismatch_context": "MISMATCH-MARK",
            "transcript": "TRANSCRIPT-MARK user: hi",
            "sandbox_protocol": PROTOCOL,
            "model": MODEL,
        },
    )
    assert await child._run() == 0
    assert fence("sandbox", TOOL_LESS_SANDBOX_NOTE) in captured["system"]
    prompt = captured["prompt"]
    _assert_user_prompt_is_volatile_only(prompt)
    assert "turn-1" in _section(prompt, "instructions")
    assert "TRANSCRIPT-MARK" in _section(prompt, "transcript")
    steering = _section(prompt, "steering")
    assert "RUBRIC-MARK" in steering and "MISMATCH-MARK" in steering


# --- clone-based context repos: pinned <context_repos> section + context_* tools -----------------


def _context_payload(tmp_path: Path) -> list[dict[str, str]]:
    root = tmp_path / "ctx-brain"
    root.mkdir()
    (root / "NOTES.md").write_text("notes\n")
    return [{"repo": "github.com/acme/brain", "path": str(root)}]


@pytest.mark.parametrize("mode", ["draft", "review"])
async def test_planner_child_pins_context_repos_when_present(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    extra: dict[str, Any] = {"context_repos": _context_payload(tmp_path)}
    if mode == "review":
        extra["current_plan"] = PLAN_MD
    captured = await _run_planner(turn_env, monkeypatch, _planner_job(mode, **extra))
    section = _section(captured["system"], "context_repos")
    assert "github.com/acme/brain" in section
    assert "context_read_file" in section


async def test_planner_child_has_no_context_repos_section_when_absent(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = await _run_planner(turn_env, monkeypatch, _planner_job("draft"))
    assert "<context_repos>" not in captured["system"]


async def test_implement_child_discover_pins_context_repos(
    turn_env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    job = _implement_job(
        "discoverer", plan_summary="SUMMARY-MARK", context_repos=_context_payload(tmp_path)
    )
    captured = await _run_implement(turn_env, monkeypatch, job)
    assert "github.com/acme/brain" in _section(captured["system"], "context_repos")


def test_context_repos_section_helper_lists_repos_or_is_empty() -> None:
    from centaur.agents.prompting import context_repos_section

    body = context_repos_section(
        {"context_repos": [{"repo": "github.com/acme/brain", "path": "/x/brain"}]}
    )
    assert body.startswith("<context_repos>") and body.endswith("</context_repos>")
    assert "github.com/acme/brain" in body
    assert "context_" in body
    assert context_repos_section({}) == ""
    assert context_repos_section({"context_repos": []}) == ""
