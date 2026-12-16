from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import WorkspaceTimeoutError
from pydantic_ai_harness import (
    ClearToolResults,
    DeduplicateFileReads,
    DetectLoops,
    ReportContextUsage,
    SummarizingCompaction,
    TieredCompaction,
    ToolOutputLimits,
)
from pydantic_ai_harness.compaction import DEFAULT_CONTEXT_WINDOW
from pydantic_ai_harness.tool_output_limits import LocalFileStore, Spill

from centaur.agents.context import (
    WORKSPACE_STALL_FAILURE,
    EnforceSoftLimit,
    GuardRedundantCapabilityLoads,
    SurfaceWorkspaceStalls,
    _file_read_key,
    context_capabilities,
    model_window,
)


def _call(name: str, args: dict[str, object]) -> ToolCallPart:
    return ToolCallPart(tool_name=name, args=json.dumps(args))


def test_file_key_identifies_local_whole_file_reads() -> None:
    # A whole-file read (no offset) keys by path + the empty window.
    assert (
        _file_read_key(_call("read_file", {"path": "src/app.py"})) == "read_file:src/app.py@0:None"
    )


def test_file_key_includes_the_read_window() -> None:
    # Identical slices collapse to one key (deduplicated); different windows stay distinct.
    same_a = _file_read_key(_call("read_file", {"path": "a.py", "offset": 100, "limit": 5}))
    same_b = _file_read_key(_call("read_file", {"path": "a.py", "offset": 100, "limit": 5}))
    other = _file_read_key(_call("read_file", {"path": "a.py", "offset": 200, "limit": 5}))
    assert same_a == same_b == "read_file:a.py@100:5"
    assert other != same_a


def test_file_key_ignores_non_read_tools() -> None:
    assert _file_read_key(_call("search_files", {"query": "widget"})) is None
    assert _file_read_key(_call("list_directory", {"path": "."})) is None


def _model(window: int | None = None) -> TestModel:
    """A model with window ``window`` via a pydantic-ai ``profile=`` override (None = unknown)."""
    if window is None:
        return TestModel()
    return TestModel(profile=ModelProfile(context_window=window))


# Every agent always has a soft limit and concrete loop settings: context_capabilities takes them
# as required ints (no "disabled" 0/None branch).
_BUDGET: dict[str, int] = {
    "soft_request_limit": 40,
    "loop_window": 10,
    "loop_repeated_call_threshold": 5,
    "loop_repeated_result_threshold": 3,
}


def _caps(window: int | None = 1_000_000, **kw: Any) -> list[Any]:
    return context_capabilities(model=_model(window), **{**_BUDGET, **kw})


def test_context_capabilities_are_ordered_cheap_first() -> None:
    # EnforceSoftLimit is always appended: every agent has a soft limit.
    caps = _caps()
    assert [type(c).__name__ for c in caps] == [
        "GuardRedundantCapabilityLoads",
        "SurfaceWorkspaceStalls",
        "DeduplicateFileReads",
        "ClearToolResults",
        "ReportContextUsage",
        "ToolOutputLimits",
        "DetectLoops",
        "EnforceSoftLimit",
    ]
    _guard, _stalls, dedup, clear, report, _tol, loops, _enforce = caps
    assert isinstance(dedup, DeduplicateFileReads)
    assert isinstance(clear, ClearToolResults)
    assert isinstance(report, ReportContextUsage)
    assert isinstance(loops, DetectLoops)
    assert clear.keep_pairs == 3
    # DetectLoops nudges (does not abort) so the model can course-correct and still return a plan;
    # EnforceSoftLimit is the hard backstop if it keeps thrashing.
    assert loops.action == "nudge"


def test_budgets_derive_from_the_model_window() -> None:
    # The window resolves via pydantic-ai (profile override here); compaction fires at 0.75 of it,
    # a single return spills over 0.25 of it, and fullness readings use the same window.
    caps = _caps(1_000_000)
    clear = next(c for c in caps if isinstance(c, ClearToolResults))
    assert clear.max_tokens == 750_000
    assert clear.max_fraction is None
    report = next(c for c in caps if isinstance(c, ReportContextUsage))
    assert report.context_window == 1_000_000
    tol = next(c for c in caps if isinstance(c, ToolOutputLimits))
    assert tol.bands[0].over == 250_000


def test_unknown_window_falls_back_to_the_harness_default() -> None:
    assert model_window(_model(None)) == DEFAULT_CONTEXT_WINDOW == 200_000
    caps = _caps(None)
    clear = next(c for c in caps if isinstance(c, ClearToolResults))
    assert clear.max_tokens == 150_000
    report = next(c for c in caps if isinstance(c, ReportContextUsage))
    assert report.context_window == 200_000
    tol = next(c for c in caps if isinstance(c, ToolOutputLimits))
    assert tol.bands[0].over == 50_000


def test_known_model_window_resolves_from_genai_prices() -> None:
    # No profile override: an id pydantic-ai/genai-prices knows resolves its nominal window offline.
    model = TestModel(model_name="claude-sonnet-4-5")
    assert model_window(model) > 0


def test_openai_configure_default_resolves_its_full_context_window() -> None:
    # `centaur configure openai` writes openai:gpt-6.2-sol; genai-prices >= 0.3.0 knows its 1.05M
    # window, so compaction does not fall back to the 200K default.
    from centaur.agents.model import ModelTurnConfig, build_model

    model = build_model(
        ModelTurnConfig(model_id="openai:gpt-6.2-sol", backend="native"),
        api_key="sk-test",
        base_url=None,
    )
    assert model_window(model) == 1_050_000


def test_genai_prices_is_pinned_at_least_0_3_0() -> None:
    # Checks the pin and the locked version only, not the lock's registry URLs: a run with uv's
    # index redirected (CI sets UV_DEFAULT_INDEX to a mirror) re-locks uv.lock in place before
    # pytest reads it, so the registry reflects the environment, not the committed file.
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    deps = tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
    assert any(d.replace(" ", "").startswith("genai-prices>=0.3") for d in deps), deps
    lock = tomllib.loads((root / "uv.lock").read_text())
    (pkg,) = [p for p in lock["package"] if p["name"] == "genai-prices"]
    major, minor = (int(x) for x in pkg["version"].split(".")[:2])
    assert (major, minor) >= (0, 3)


def test_tool_output_cap_installs_spill_capability() -> None:
    # A single oversized return is spilled to a file instead of kept inline. The cap is
    # token-measured and uses a LocalFileStore (works with no/read-only workspace).
    caps = _caps()
    tol = next(c for c in caps if isinstance(c, ToolOutputLimits))
    assert tol.over_tokens is True
    assert isinstance(tol.store, LocalFileStore)
    assert len(tol.bands) == 1
    band = tol.bands[0]
    assert isinstance(band.action, Spill)
    # Spill is lossless; its fallback is a bounded truncation for when no store accepts the write.
    assert band.action.then is not None


def test_budgets_are_floored_for_a_tiny_window() -> None:
    # A tiny window can't set a trigger that spills ordinary returns or compacts every request.
    from centaur.agents.context import _MIN_COMPACTION_TOKENS, _MIN_TOOL_OUTPUT_CAP_TOKENS

    caps = _caps(8_000)
    tol = next(c for c in caps if isinstance(c, ToolOutputLimits))
    assert tol.bands[0].over == _MIN_TOOL_OUTPUT_CAP_TOKENS
    clear = next(c for c in caps if isinstance(c, ClearToolResults))
    assert clear.max_tokens == _MIN_COMPACTION_TOKENS


def test_no_summarization_tier_by_default() -> None:
    # Default (planner) path: the compactor is a lone ClearToolResults, no model-calling summarizer.
    caps = _caps()
    assert not any(isinstance(c, (TieredCompaction, SummarizingCompaction)) for c in caps)
    assert any(isinstance(c, ClearToolResults) for c in caps)


def test_summarize_wraps_clear_then_summarize_in_a_tier_gate() -> None:
    # implement/verify opt in: a TieredCompaction replaces the lone clear, gated at the same
    # window-derived target, escalating ClearToolResults -> SummarizingCompaction.
    caps = _caps(1_000_000, summarize=True)
    names = [type(c).__name__ for c in caps]
    assert names == [
        "GuardRedundantCapabilityLoads",
        "SurfaceWorkspaceStalls",
        "DeduplicateFileReads",
        "TieredCompaction",
        "ReportContextUsage",
        "ToolOutputLimits",
        "DetectLoops",
        "EnforceSoftLimit",
    ]
    tier = next(c for c in caps if isinstance(c, TieredCompaction))
    assert tier.target_tokens == 750_000
    assert tier.target_fraction is None
    assert [type(t).__name__ for t in tier.tiers] == [
        "ClearToolResults",
        "SummarizingCompaction",
    ]


def test_summarizer_inherits_the_provider_output_default() -> None:
    # No centaur-stored output budget: the summary call uses the provider profile's max-output
    # default (capped by pydantic-ai), so no max_tokens is pinned here.
    caps = _caps(summarize=True)
    tier = next(c for c in caps if isinstance(c, TieredCompaction))
    summarizer = next(t for t in tier.tiers if isinstance(t, SummarizingCompaction))
    assert not (summarizer.model_settings or {}).get("max_tokens")


def test_summarizer_keeps_a_small_bounded_suffix() -> None:
    # The summarizer only rewrites OLDER messages, so a too-large verbatim suffix could exceed the
    # target on its own and make the gate re-summarize every request without relieving pressure.
    # Keep the retained tail small; combined with the 0.25*window single-return cap it stays well
    # under a ~0.75*window target. This pins that intent so it can't silently drift back up.
    from centaur.agents.context import _SUMMARIZE_KEEP_MESSAGES

    assert _SUMMARIZE_KEEP_MESSAGES <= 20
    caps = _caps(summarize=True)
    tier = next(c for c in caps if isinstance(c, TieredCompaction))
    summarizer = next(t for t in tier.tiers if isinstance(t, SummarizingCompaction))
    assert summarizer.keep_messages == _SUMMARIZE_KEEP_MESSAGES


def test_context_capabilities_always_append_the_soft_limit_enforcer() -> None:
    caps = _caps(soft_request_limit=75)
    enforcers = [c for c in caps if isinstance(c, EnforceSoftLimit)]
    assert len(enforcers) == 1
    assert enforcers[0].soft_request_limit == 75
    # The load-guard is handed the same soft cap, so it can neutralize a capped load_capability.
    guard = next(c for c in caps if isinstance(c, GuardRedundantCapabilityLoads))
    assert guard.soft_request_limit == 75


def test_context_capabilities_require_the_soft_limit_and_loop_settings() -> None:
    for missing in _BUDGET:
        kw = {k: v for k, v in _BUDGET.items() if k != missing}
        with pytest.raises(TypeError):
            context_capabilities(model=_model(), **kw)  # type: ignore[arg-type]


def test_soft_limit_capabilities_require_a_soft_request_limit() -> None:
    with pytest.raises(TypeError):
        EnforceSoftLimit()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        GuardRedundantCapabilityLoads()  # type: ignore[call-arg]


def test_context_capabilities_pass_loop_thresholds_through() -> None:
    caps = _caps(loop_window=8, loop_repeated_call_threshold=4, loop_repeated_result_threshold=2)
    loops = next(c for c in caps if isinstance(c, DetectLoops))
    assert loops.window == 8
    assert loops.repeated_call_threshold == 4
    assert loops.repeated_result_threshold == 2


def test_small_loop_thresholds_are_passed_straight_through() -> None:
    # No `or None` translation: the configured ints reach DetectLoops as-is.
    caps = _caps(loop_repeated_call_threshold=2, loop_repeated_result_threshold=2)
    loops = next(c for c in caps if isinstance(c, DetectLoops))
    assert loops.repeated_call_threshold == 2
    assert loops.repeated_result_threshold == 2


def _defs(*names: str) -> list[ToolDefinition]:
    return [ToolDefinition(name=n, parameters_json_schema={}) for n in names]


def _ctx(requests: int) -> Any:
    """A fake RunContext carrying a usage.requests count and a recording enqueue()."""
    enqueued: list[Any] = []
    return SimpleNamespace(
        usage=SimpleNamespace(requests=requests),
        enqueue=enqueued.append,
        _enqueued=enqueued,
    )


async def test_enforce_soft_limit_drops_all_function_tools_at_the_cap() -> None:
    cap = EnforceSoftLimit(soft_request_limit=75)
    defs = _defs("read_file", "search_code", "search_commit_diff")

    below = _ctx(50)
    kept = await cap.prepare_tools(below, list(defs))
    assert {t.name for t in kept} == {
        "read_file",
        "search_code",
        "search_commit_diff",
    }
    assert below._enqueued == []  # below the cap: untouched, no notice

    # At the cap EVERY function tool is dropped (no suffix allow-list) so the model cannot re-call
    # any withdrawn tool, including tools a suffix allow-list would miss.
    at = _ctx(75)
    withdrawn = await cap.prepare_tools(at, list(defs))
    assert withdrawn == []
    assert len(at._enqueued) == 1  # finalize notice injected


async def test_enforce_soft_limit_notice_is_reinjected_every_capped_request() -> None:
    from pydantic_ai.messages import SystemPromptPart

    from centaur.agents.context import _FINALIZE_NOTICE

    cap = EnforceSoftLimit(soft_request_limit=75)
    first = _ctx(80)
    await cap.prepare_tools(first, _defs("read_file"))
    assert len(first._enqueued) == 1
    part = first._enqueued[0]
    assert isinstance(part, SystemPromptPart)
    assert part.content == _FINALIZE_NOTICE
    assert part.scope == "request"
    # Re-injected (not a one-shot) so a model that stalls still sees it.
    second = _ctx(81)
    await cap.prepare_tools(second, _defs("read_file"))
    assert len(second._enqueued) == 1


async def test_enforce_soft_limit_leaves_tools_alone_just_below_the_cap() -> None:
    cap = EnforceSoftLimit(soft_request_limit=1)
    defs = _defs("read_file")
    below = _ctx(0)
    assert [t.name for t in await cap.prepare_tools(below, list(defs))] == ["read_file"]
    assert below._enqueued == []
    at = _ctx(1)
    assert await cap.prepare_tools(at, list(defs)) == []
    assert len(at._enqueued) == 1


async def test_enforce_soft_limit_is_inert_for_a_tool_less_turn() -> None:
    # The judge has no function tools: past the cap there is nothing to withdraw.
    cap = EnforceSoftLimit(soft_request_limit=1)
    assert await cap.prepare_tools(_ctx(5), []) == []


def _load_ctx(active: set[str], *, requests: int = 0) -> Any:
    """A fake RunContext exposing active_capability_ids (+ usage.requests) for the load-guard."""
    return SimpleNamespace(active_capability_ids=active, usage=SimpleNamespace(requests=requests))


async def test_guard_short_circuits_reload_of_active_skill() -> None:
    # The regression: a re-load of an already-active skill must NOT reach the core loader (which
    # raises the fatal "already active" ModelRetry). The guard returns a benign success instead.
    guard = GuardRedundantCapabilityLoads(soft_request_limit=40)
    called = False

    async def handler(_args: Any) -> Any:  # the core loader; must not run
        nonlocal called
        called = True
        raise AssertionError("handler should not be called for an already-active capability")

    result = await guard.wrap_tool_execute(
        _load_ctx({"docs"}),
        call=_call("load_capability", {"id": "docs"}),
        tool_def=ToolDefinition(name="load_capability", parameters_json_schema={}),
        args={"id": "docs"},
        handler=handler,
    )
    assert called is False
    # Returns the successful-load shape so the model sees a normal return, not an error.
    assert "already active" in result.return_value["message"]


async def test_guard_passes_through_load_of_inactive_skill() -> None:
    # A genuine load (not yet active) must flow to the core loader untouched, so other skills can
    # still be loaded — the whole reason we do NOT withdraw the load_capability tool.
    guard = GuardRedundantCapabilityLoads(soft_request_limit=40)
    sentinel = object()

    async def handler(args: Any) -> Any:
        assert args == {"id": "other_skill"}
        return sentinel

    result = await guard.wrap_tool_execute(
        _load_ctx({"docs"}),  # a different skill is active
        call=_call("load_capability", {"id": "other_skill"}),
        tool_def=ToolDefinition(name="load_capability", parameters_json_schema={}),
        args={"id": "other_skill"},
        handler=handler,
    )
    assert result is sentinel


async def test_guard_neutralizes_any_load_past_the_soft_cap() -> None:
    # Belt-and-suspenders: once past the soft cap, even a NOT-yet-active load is short-circuited
    # (exploration is closed), so a load_capability storm can't recur if the tool_choice pin ever
    # regresses. Keyed off usage.requests >= soft_request_limit.
    guard = GuardRedundantCapabilityLoads(soft_request_limit=40)
    called = False

    async def handler(_args: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("handler must not run for a capped load")

    result = await guard.wrap_tool_execute(
        _load_ctx(set(), requests=41),  # nothing active, but past the cap
        call=_call("load_capability", {"id": "other_skill"}),
        tool_def=ToolDefinition(name="load_capability", parameters_json_schema={}),
        args={"id": "other_skill"},
        handler=handler,
    )
    assert called is False
    assert "already active" in result.return_value["message"]


async def test_guard_passes_through_load_below_the_soft_cap() -> None:
    # Below the cap with the capped behaviour configured, a genuine (not-active) load still flows to
    # the core loader: exploration is still open.
    guard = GuardRedundantCapabilityLoads(soft_request_limit=40)
    sentinel = object()

    async def handler(args: Any) -> Any:
        return sentinel

    result = await guard.wrap_tool_execute(
        _load_ctx(set(), requests=10),
        call=_call("load_capability", {"id": "other_skill"}),
        tool_def=ToolDefinition(name="load_capability", parameters_json_schema={}),
        args={"id": "other_skill"},
        handler=handler,
    )
    assert result is sentinel


async def test_guard_ignores_non_load_tools() -> None:
    guard = GuardRedundantCapabilityLoads(soft_request_limit=40)
    sentinel = object()

    async def handler(_args: Any) -> Any:
        return sentinel

    result = await guard.wrap_tool_execute(
        _load_ctx({"docs"}),
        call=_call("read_file", {"path": "a.py"}),
        tool_def=ToolDefinition(name="read_file", parameters_json_schema={}),
        args={"path": "a.py"},
        handler=handler,
    )
    assert result is sentinel


# --- SurfaceWorkspaceStalls: a bare workspace grace-period TimeoutError is a failed call ----------


async def _run_stall_guard(exc: BaseException | None, result: object = None) -> Any:
    async def handler(_args: Any) -> Any:
        if exc is not None:
            raise exc
        return result

    return await SurfaceWorkspaceStalls().wrap_tool_execute(
        SimpleNamespace(),
        call=_call("shell", {"command": "make check"}),
        tool_def=ToolDefinition(name="shell", parameters_json_schema={}),
        args={"command": "make check"},
        handler=handler,
    )


async def test_stall_guard_turns_a_bare_timeout_into_a_failed_tool_call() -> None:
    # pydantic-ai's LocalWorkspace raises a BARE TimeoutError when a helper process misses its
    # spawn/reap grace period; unconverted, it aborts the turn. The guard reports it instead.
    stall = TimeoutError("local workspace subprocess operation exceeded its grace period")
    with pytest.raises(ToolFailed) as info:
        await _run_stall_guard(stall)
    assert info.value.message == WORKSPACE_STALL_FAILURE
    assert info.value.__cause__ is stall


async def test_stall_guard_leaves_a_real_command_timeout_alone() -> None:
    # A real command timeout is a WorkspaceTimeoutError (also a TimeoutError): the shell tool's own
    # policy owns it, so the guard must not rewrite it.
    real = WorkspaceTimeoutError("command timed out after 30s")
    with pytest.raises(WorkspaceTimeoutError) as info:
        await _run_stall_guard(real)
    assert info.value is real


async def test_stall_guard_passes_other_errors_and_results_through() -> None:
    boom = RuntimeError("boom")
    with pytest.raises(RuntimeError) as info:
        await _run_stall_guard(boom)
    assert info.value is boom
    sentinel = object()
    assert await _run_stall_guard(None, sentinel) is sentinel
