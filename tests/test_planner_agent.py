from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness import WarnNearLimits

from centaur.agents.planner.agent import build_plan_reviewer, build_planner
from centaur.agents.prompting import sandbox_section
from centaur.agents.reflect.agent import build_judge
from centaur.plans import PlanContent, PlanReview

# A valid PlanContent as JSON text: with PromptedOutput the model emits the structured result as its
# text reply (not a tool call), so TestModel must return parseable JSON, not its dummy placeholder.
_VALID_PLAN_JSON = json.dumps(
    PlanContent(title="Widget", executive_summary="Build it.", details="The plan.").model_dump()
)
_VALID_REVIEW_JSON = json.dumps(PlanReview(verdict="approve", summary="Looks good.").model_dump())


def _plan_model(call_tools: list[str] | None = None) -> TestModel:
    """A TestModel that drives the given tools, then emits a valid PlanContent as its text reply."""
    return TestModel(call_tools=call_tools or [], custom_output_text=_VALID_PLAN_JSON)


def _warn_capability(agent: Any) -> WarnNearLimits:
    """Pull the single WarnNearLimits out of the agent's composed capability tree."""
    found = [c for c in agent.root_capability.capabilities if isinstance(c, WarnNearLimits)]
    assert len(found) == 1, f"expected exactly one WarnNearLimits, got {len(found)}"
    return found[0]


def test_warnings_start_at_warning_start_and_turn_critical_at_the_soft_limit(
    tmp_path: Path,
) -> None:
    # Warnings begin at warning_start (ahead of tool withdrawal) and become CRITICAL exactly at the
    # soft limit: critical_remaining_iterations = request_limit - soft_request_limit.
    agent = _build(tmp_path, request_limit=150, soft_request_limit=120, warning_start=90)
    warn = _warn_capability(agent)
    assert warn.max_iterations == 150
    assert warn.warning_threshold == pytest.approx(90 / 150)
    assert warn.critical_remaining_iterations == 30


def test_context_capabilities_are_wired(tmp_path: Path) -> None:
    from pydantic_ai_harness import (
        ClearToolResults,
        DeduplicateFileReads,
        DetectLoops,
        ReportContextUsage,
    )

    from centaur.agents.context import EnforceSoftLimit

    agent = _build(tmp_path)  # _build passes soft_request_limit=40, loop 7/4/2
    names = {type(c).__name__ for c in agent.root_capability.capabilities}
    assert {
        DeduplicateFileReads.__name__,
        ClearToolResults.__name__,
        ReportContextUsage.__name__,
        DetectLoops.__name__,
        EnforceSoftLimit.__name__,
    } <= names
    enforcer = next(
        c for c in agent.root_capability.capabilities if isinstance(c, EnforceSoftLimit)
    )
    assert enforcer.soft_request_limit == 40
    loops = next(c for c in agent.root_capability.capabilities if isinstance(c, DetectLoops))
    assert (loops.window, loops.repeated_call_threshold, loops.repeated_result_threshold) == (
        7,
        4,
        2,
    )
    assert agent._max_tool_retries == 3


def test_sandbox_protocol_is_pinned_as_a_system_section_not_prepended() -> None:
    # The parent renders the protocol from the resolved policy and threads it via the payload; the
    # child pins it as a <sandbox> system section (never compacted). Absent -> no section.
    protocol = "Sandbox protocol. Network egress is limited to: gw.example."
    assert sandbox_section({"sandbox_protocol": protocol}) == f"<sandbox>\n{protocol}\n</sandbox>"
    assert sandbox_section({}) == ""


async def test_reviewer_shares_grounding_and_returns_plan_review(tmp_path: Path) -> None:
    # The reviewer is built like the planner (same read-only grounding + context stack) but outputs
    # a PlanReview, so the loop can route on its verdict.
    from pydantic_ai_harness import (
        ClearToolResults,
        DeduplicateFileReads,
        DetectLoops,
        ReportContextUsage,
    )

    from centaur.agents.context import EnforceSoftLimit

    reviewer = _build(tmp_path, builder=build_plan_reviewer)
    # Output is prompted (schema in the prompt), so assert behaviour, not the spec type: it parses
    # the model's text reply into a PlanReview.
    with reviewer.override(model=TestModel(call_tools=[], custom_output_text=_VALID_REVIEW_JSON)):
        result = await reviewer.run("review it")
    assert isinstance(result.output, PlanReview)
    names = {type(c).__name__ for c in reviewer.root_capability.capabilities}
    assert {
        DeduplicateFileReads.__name__,
        ClearToolResults.__name__,
        ReportContextUsage.__name__,
        DetectLoops.__name__,
        EnforceSoftLimit.__name__,
        WarnNearLimits.__name__,
    } <= names


def _target_repo(tmp_path: Path) -> Path:
    """A minimal checked-out target repo: an instruction file, a source file, a .git marker."""
    repo = tmp_path / "target"
    repo.mkdir()
    (repo / "AGENTS.md").write_text("# Target\nRun `make test` for the suite.\n", encoding="utf-8")
    (repo / "app.py").write_text("class Widget:\n    pass\n", encoding="utf-8")
    (repo / ".git").mkdir()  # repo_root marker for RepoContext(walk_up="repo_root")
    return repo


def _build(tmp_path: Path, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = dict(
        model=TestModel(),
        settings=ModelSettings(),
        request_limit=50,
        target_worktree=_target_repo(tmp_path),
        soft_request_limit=40,
        warning_start=30,
        tool_retries=3,
        loop_window=7,
        loop_repeated_call_threshold=4,
        loop_repeated_result_threshold=2,
    )
    builder = overrides.pop("builder", build_planner)
    kwargs.update(overrides)
    return builder(**kwargs)


async def _first_request_instructions(agent: Any) -> str:
    """Run the agent with a no-op TestModel and return the instructions the model first saw."""
    result = await agent.run("Write a plan for task-1.")
    request = next(m for m in result.all_messages() if isinstance(m, ModelRequest))
    return request.instructions or ""


async def test_repo_context_autoloads_target_instruction_file(tmp_path: Path) -> None:
    # RepoContext autoloads the repo's own guidance (AGENTS.md).
    agent = _build(tmp_path)
    with agent.override(model=_plan_model()):
        instructions = await _first_request_instructions(agent)
    assert "Run `make test` for the suite." in instructions


async def test_planner_runs_end_to_end_and_returns_structured_plan(tmp_path: Path) -> None:
    agent = _build(tmp_path)
    # Drive the real read-only grounding tools over the target checkout, then emit a structured
    # PlanContent.
    tools = ["read_file", "list_directory", "search_files", "find_files"]
    with agent.override(model=_plan_model(tools)):
        result = await agent.run("Write a plan for task-1.")
    assert isinstance(result.output, PlanContent)
    assert result.output.title
    assert result.output.details


async def test_planner_file_tools_work_without_shell(tmp_path: Path, monkeypatch: Any) -> None:
    # The sandbox has no rg/git on PATH; the read-only file tools must fall back to file walks and
    # RepoContext must still autoload the instruction file.
    monkeypatch.setenv("PATH", "/nonexistent")
    agent = _build(tmp_path)
    with agent.override(model=_plan_model()):
        instructions = await _first_request_instructions(agent)
    assert "Run `make test` for the suite." in instructions


# --- reasoning effort reaches the agent's model settings ------------------------------------------


@pytest.mark.parametrize("builder", [build_planner, build_plan_reviewer])
def test_builders_use_the_given_model_and_settings(tmp_path: Path, builder: Any) -> None:
    # The child builds the model + generic settings (agents/model.py); builders only thread them.
    model = TestModel()
    settings = ModelSettings(thinking="high", cache=True)
    agent = _build(tmp_path, builder=builder, model=model, settings=settings)
    assert agent.model is model
    assert agent.model_settings == settings
    assert "openai_reasoning_effort" not in (agent.model_settings or {})


# --- AgentParams: one source of truth for the model/budget/loop signature -------------------------

_MODEL = TestModel()
# Every budget field is required (config.py is the single home for defaults); only the
# instrument keeps a default.
_REQUIRED = {
    "model": _MODEL,
    "settings": ModelSettings(thinking="high", cache=True),
    "request_limit": 50,
    "soft_request_limit": 40,
    "warning_start": 30,
    "tool_retries": 2,
    "loop_window": 7,
    "loop_repeated_call_threshold": 4,
    "loop_repeated_result_threshold": 2,
}
_FULL = {**_REQUIRED, "instrument": None}


def test_agent_params_holds_exactly_the_shared_model_fields() -> None:
    import dataclasses

    from centaur.agents.planner.agent import AgentParams

    assert dataclasses.is_dataclass(AgentParams)
    assert {f.name for f in dataclasses.fields(AgentParams)} == set(_FULL)


def test_agent_params_has_no_budget_defaults() -> None:
    import dataclasses

    from centaur.agents.planner.agent import AgentParams

    defaulted = {
        f.name
        for f in dataclasses.fields(AgentParams)
        if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING
    }
    assert defaulted == {"instrument"}
    assert AgentParams(**_REQUIRED).instrument is None


def test_agent_params_requires_the_model_identity_and_budget() -> None:
    from centaur.agents.planner.agent import AgentParams

    for missing in _REQUIRED:
        kw = {k: v for k, v in _REQUIRED.items() if k != missing}
        with pytest.raises(TypeError):
            AgentParams(**kw)


def test_agent_params_is_frozen() -> None:
    import dataclasses

    from centaur.agents.planner.agent import AgentParams

    params = AgentParams(**_REQUIRED)
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.request_limit = 1  # type: ignore[misc]


def test_agent_params_rejects_grounding_args() -> None:
    # Grounding/output args are NOT part of the shared model signature.
    from centaur.agents.planner.agent import AgentParams

    for extra in ("context_roots", "target_worktree", "worktree", "shell_env", "pinned"):
        with pytest.raises(TypeError):
            AgentParams(**_REQUIRED, **{extra: None})


def test_grounded_agent_takes_params(tmp_path: Path) -> None:
    # The typed inner form: _grounded_agent accepts one AgentParams instead of ~16 kwargs and yields
    # the same planner agent the public builder does.
    import centaur.agents.planner.agent as planner_agent
    from _agent_fingerprint import fingerprint

    params = planner_agent.AgentParams(**_FULL)
    built = planner_agent._grounded_agent(
        name="planner",
        output_type=PlanContent,
        instructions=["role"],
        target_worktree=tmp_path,
        params=params,
    )
    expected = build_planner(target_worktree=tmp_path, **_FULL)
    assert fingerprint(built) == fingerprint(expected)


def _builders() -> dict[str, tuple[Any, dict[str, Any]]]:
    import centaur.agents.implement.agent as ia
    import centaur.agents.verify.agent as va

    tree = Path("/tmp")
    coder = {"worktree": tree, "shell_env": {}}
    return {
        "planner": (build_planner, {"target_worktree": tree}),
        "plan_reviewer": (build_plan_reviewer, {"target_worktree": tree}),
        "implementer": (ia.build_implementer, coder),
        "test_author": (ia.build_test_author, coder),
        "discoverer": (ia.build_discoverer, coder),
        "warmer": (ia.build_warmer, coder),
        "reviewer": (ia.build_reviewer, {"worktree": tree, "shell_env": {}}),
        "verifier": (va.build_verifier, coder),
        "judge": (build_judge, {}),
    }


_SNAPSHOT = json.loads((Path(__file__).parent / "agent_fingerprints.json").read_text("utf-8"))


@pytest.mark.parametrize("name", sorted(_SNAPSHOT))
def test_builder_is_equivalent_to_the_pre_refactor_agent(name: str) -> None:
    # agent_fingerprints.json pins each builder's structure: the WarnNearLimits threshold, the
    # context/loop capabilities (budgets derived from the model window), tool retries, model
    # settings and output type, with every (required) knob set.
    from _agent_fingerprint import fingerprint

    builder, grounding = _builders()[name]
    full = json.loads(json.dumps(fingerprint(builder(**grounding, **_FULL))))
    assert full == _SNAPSHOT[name]["full"]


def test_fingerprint_snapshot_covers_every_builder_including_the_judge() -> None:
    assert set(_SNAPSHOT) == set(_builders())


# --- optional clone-based context repos via the context_* tools ----------------------------------

_CONTEXT_TOOLS = {"context_list_directory", "context_read_file", "context_find_files"}


def _streaming(script: Any) -> FunctionModel:
    """A FunctionModel serving ``script`` for both plain and streamed requests.

    Harness ``RepoContext`` listens to run events, so pydantic-ai streams every model request.
    """
    from pydantic_ai.messages import TextPart

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> Any:
        for i, part in enumerate(script(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            elif isinstance(part, ToolCallPart):
                yield {i: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str())}

    return FunctionModel(script, stream_function=stream)


async def _offered_tools(agent: Any, output_json: str = _VALID_PLAN_JSON) -> set[str]:
    from pydantic_ai.messages import TextPart

    seen: set[str] = set()

    def capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.update(t.name for t in info.function_tools)
        return ModelResponse(parts=[TextPart(output_json)])

    with agent.override(model=_streaming(capture)):
        await agent.run("Write a plan for task-1.")
    return seen


def _context_repo(tmp_path: Path) -> Path:
    root = tmp_path / "brain"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "NOTES.md").write_text("context-repo-marker: use the widget registry\n")
    return root


@pytest.mark.parametrize(
    ("builder", "output"),
    [(build_planner, _VALID_PLAN_JSON), (build_plan_reviewer, _VALID_REVIEW_JSON)],
)
async def test_planner_builders_expose_no_skills_or_context_tools(
    tmp_path: Path, builder: Any, output: str
) -> None:
    agent = _build(tmp_path, builder=builder)
    names = {type(c).__name__ for c in agent.root_capability.capabilities}
    assert "Skills" not in names
    tools = await _offered_tools(agent, output)
    assert "load_capability" not in tools
    assert not (tools & _CONTEXT_TOOLS), "context tools appear only when context roots are given"


@pytest.mark.parametrize(
    ("builder", "output"),
    [(build_planner, _VALID_PLAN_JSON), (build_plan_reviewer, _VALID_REVIEW_JSON)],
)
async def test_context_tools_appear_when_context_roots_are_given(
    tmp_path: Path, builder: Any, output: str
) -> None:
    agent = _build(
        tmp_path, builder=builder, context_roots={"github.com/acme/brain": _context_repo(tmp_path)}
    )
    tools = await _offered_tools(agent, output)
    assert tools >= _CONTEXT_TOOLS
    # The target-repo file tools are still there (primary grounding unchanged).
    assert {"read_file", "list_directory"} <= tools


async def test_empty_context_roots_add_no_context_tools(tmp_path: Path) -> None:
    agent = _build(tmp_path, context_roots={})
    assert not (await _offered_tools(agent)) & _CONTEXT_TOOLS


def _scripted_context_read(
    repo: str, path: str, output_json: str
) -> tuple[FunctionModel, list[str]]:
    """A model that calls ``context_read_file`` once, records the tool return, then answers."""
    from pydantic_ai.messages import TextPart

    returns: list[str] = []

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for message in messages:
            for part in getattr(message, "parts", []):
                if isinstance(part, ToolReturnPart) and part.tool_name == "context_read_file":
                    returns.append(str(part.content))
        if returns:
            return ModelResponse(parts=[TextPart(output_json)])
        return ModelResponse(
            parts=[ToolCallPart("context_read_file", {"repo": repo, "path": path})]
        )

    return _streaming(script), returns


async def test_planner_reads_a_context_repo_file_end_to_end(tmp_path: Path) -> None:
    repo = "github.com/acme/brain"
    agent = _build(tmp_path, context_roots={repo: _context_repo(tmp_path)})
    model, returns = _scripted_context_read(repo, "docs/NOTES.md", _VALID_PLAN_JSON)
    with agent.override(model=model):
        result = await agent.run("Write a plan for task-1.")
    assert isinstance(result.output, PlanContent)
    assert returns and "context-repo-marker: use the widget registry" in returns[0]


async def test_implement_discoverer_reads_a_context_repo_file_end_to_end(tmp_path: Path) -> None:
    import centaur.agents.implement.agent as ia
    from centaur.agents.implement.types import RepoGuide

    repo = "github.com/acme/brain"
    worktree = _target_repo(tmp_path)
    guide = json.dumps(RepoGuide(summary="uv", targets=[]).model_dump())
    agent = ia.build_discoverer(
        worktree=worktree,
        shell_env={},
        context_roots={repo: _context_repo(tmp_path)},
        **_REQUIRED,
    )
    model, returns = _scripted_context_read(repo, "docs/NOTES.md", guide)
    with agent.override(model=model):
        result = await agent.run("Discover.")
    assert isinstance(result.output, RepoGuide)
    assert returns and "context-repo-marker: use the widget registry" in returns[0]


# --- one budget stack for every agent ------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(_builders()))
def test_every_builder_gets_the_same_budget_and_loop_stack(name: str) -> None:
    from pydantic_ai_harness import DetectLoops

    from centaur.agents.context import EnforceSoftLimit

    builder, grounding = _builders()[name]
    agent = builder(**grounding, **_FULL)
    caps = agent.root_capability.capabilities
    warn = _warn_capability(agent)
    assert warn.max_iterations == _FULL["request_limit"]
    # Warnings begin at warning_start, strictly before the soft limit (advance notice) ...
    starts_at = warn.warning_threshold * warn.max_iterations
    assert starts_at == pytest.approx(_FULL["warning_start"])
    assert starts_at < _FULL["soft_request_limit"]
    # ... and turn CRITICAL exactly when the tools are withdrawn.
    assert warn.critical_remaining_iterations == (
        _FULL["request_limit"] - _FULL["soft_request_limit"]
    )
    (enforce,) = [c for c in caps if isinstance(c, EnforceSoftLimit)]
    assert enforce.soft_request_limit == _FULL["soft_request_limit"]
    (loops,) = [c for c in caps if isinstance(c, DetectLoops)]
    assert loops.window == _FULL["loop_window"]
    assert loops.repeated_call_threshold == _FULL["loop_repeated_call_threshold"]
    assert loops.repeated_result_threshold == _FULL["loop_repeated_result_threshold"]
    assert agent._max_tool_retries == _FULL["tool_retries"]


def test_agent_params_budget_capabilities_is_the_single_threshold_helper() -> None:
    from centaur.agents.planner.agent import AgentParams

    params = AgentParams(**_REQUIRED)
    caps = params.budget_capabilities()
    assert isinstance(caps[0], WarnNearLimits)
    assert caps[0].max_iterations == 50
    assert caps[0].warning_threshold == pytest.approx(30 / 50)
    assert caps[0].critical_remaining_iterations == 10


@pytest.mark.parametrize("name", sorted(_builders()))
def test_every_builder_system_prompt_carries_one_budget_section(name: str) -> None:
    builder, grounding = _builders()[name]
    agent = builder(**grounding, **_FULL)
    entries = (getattr(s, "instruction", s) for s in agent._instructions)
    text = "\n".join(s for s in entries if isinstance(s, str))
    assert text.count("<budget>") == 1
    budget = text.split("<budget>", 1)[1].split("</budget>", 1)[0]
    for number in ("50", "30", "40", "2"):
        assert number in budget, (name, number)
