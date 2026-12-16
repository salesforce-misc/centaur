"""Shared context- and budget-management capabilities for the sandboxed agents.

The grounding agent (the planner) re-reads files and accumulates large tool results over a turn.
Because tool returns persist in history and are re-sent on every later request, an unmanaged
turn's cost grows super-linearly in the number of requests, and a model can thrash — re-reading the
same file slice dozens of times — until it exhausts the request budget and loses the turn to
``UsageLimitExceeded``. These capabilities bound that, in layers:

* ``DeduplicateFileReads`` — blanks superseded reads of the same slice (zero-cost, no LLM). Saves
  *tokens*, not requests.
* ``ToolOutputLimits`` — reduces a single oversized tool *return* at the moment it is produced
  (spill-to-file with a preview, truncate on fallback), so one giant result cannot be re-sent on
  every later request. This is the ONLY layer that bounds a *single* return: ``ClearToolResults``
  trims the oldest results and a lone oversized newest one still busts the window before it helps.
* ``TieredCompaction`` — the compaction gate. When history passes the derived token target it runs
  cheap-to-expensive tiers until it fits: first ``ClearToolResults`` (blank the oldest tool results
  past a keep window — zero model cost), then, only if that is not enough, ``SummarizingCompaction``
  (replace the older messages with a model-written structured summary). Summarizing costs a model
  call and a request, and it rewrites the prefix (a prompt-cache bust), so it is deliberately the
  last resort behind the free clear pass, reached only on a session that genuinely approaches the
  window. Each tier's own trigger is bypassed; the gate's target drives escalation.
* ``ReportContextUsage`` — emits a context-fullness reading before each request, recorded onto the
  active trace span so we can see whether a turn was context-bound (observe-only).
* ``DetectLoops`` — *nudges* the model when it repeats the same action without progress (re-reading
  the same slice), so it can course-correct and still produce output; the tight thrash loop is the
  dominant failure mode, and the nudge interrupts it long before the budget runs out.
* :class:`EnforceSoftLimit` — the backstop: once the run passes the soft request cap, *withdraws*
  the exploration tools so the model must finalize its structured output instead of thrashing into
  the hard cap. This is the enforced counterpart to ``WarnNearLimits`` (which only warns).
* :class:`SurfaceWorkspaceStalls`: reports a stalled workspace helper process (pydantic-ai's bare
  grace-period ``TimeoutError``) as a failed tool call the model can retry, instead of letting it
  abort the whole turn.

They are returned as a list so an agent can splice them into its ``capabilities`` — a single shared
definition, so any future grounding agent gets identical context behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import WrapToolExecuteHandler
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import SystemPromptPart, ToolCallPart, ToolReturn
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import WorkspaceError
from pydantic_ai_harness import (
    ClearToolResults,
    DeduplicateFileReads,
    DetectLoops,
    ReportContextUsage,
    SummarizingCompaction,
    TieredCompaction,
    ToolOutputLimits,
)
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ContextUsageMeasuredEvent,
    resolve_context_window,
)
from pydantic_ai_harness.tool_output_limits import (
    READ_TOOL_RESULT_KIND,
    Band,
    LocalFileStore,
    Spill,
    Truncate,
)


def _file_read_key(call: ToolCallPart) -> str | None:
    """Stable identity for a file-read tool call, or ``None`` when the call is not a file read.

    Covers the harness ``read_file`` tool the agents expose over the target worktree, keyed by
    ``path``.

    The key includes the read *window* (``offset``/``limit``), so two reads collapse only when they
    request the **same slice** of the same file. This deduplicates the exact waste we see in
    practice — a model re-reading identical ``(path, offset, limit)`` slices many times in a turn —
    while never blanking a genuinely different page of the same file (a distinct window is a
    distinct key). A whole-file read (no offset) keys the same as any other whole-file read.
    """
    try:
        args = call.args_as_dict()
    except (TypeError, ValueError):
        return None
    offset = args.get("offset") or 0
    limit = args.get("limit")
    window = f"@{offset}:{limit}"
    if call.tool_name == "read_file":
        path = args.get("path")
        return f"read_file:{path}{window}" if isinstance(path, str) else None
    return None


# Injected alongside the withdrawal so the model is TOLD exploration is closed. The forced tool
# choice (below) already makes `final_result` the only callable tool, but the notice explains *why*
# so the finalized output reflects the budget stop rather than reading as a confused dead end.
_FINALIZE_NOTICE = (
    "Request budget reached: exploration is closed for this turn. The read/search tools are gone "
    "and you can only call `final_result` now. Produce your final structured output from what you "
    "have already gathered; note any gaps in the appropriate field."
)


# The framework-managed deferred-capability loader tool; its name is stable in pydantic-ai.
_LOAD_CAPABILITY_TOOL = "load_capability"


@dataclass(kw_only=True)
class GuardRedundantCapabilityLoads(AbstractCapability[Any]):
    """Make a redundant ``load_capability`` on an ALREADY-ACTIVE skill a harmless no-op.

    pydantic-ai lists every deferred capability as "loadable" on every turn (to keep the prompt
    cache's prefix stable) and bounces a re-load of an already-active one with an "already active"
    ``ModelRetry`` — on the documented assumption it costs "one occasional wasted retry". A model
    that *fixates* breaks that: it re-calls the identical load until it exhausts the tool retry cap,
    and ``UnexpectedModelBehavior`` then kills the whole turn (observed: 11 identical
    ``load_capability`` calls discarding 90+ good grounding steps).

    DetectLoops cannot catch this — it scans completed ``ToolReturnPart``s across steps, but a
    ``ModelRetry`` re-call never becomes a return part. So we intercept the one tool where the
    framework turns a no-op into a retryable error: via ``wrap_tool_execute``, a ``load_capability``
    whose id is already active returns a benign success INSTEAD of running the core loader (which
    would raise). ``load_capability`` stays fully functional for not-yet-loaded skills — only the
    redundant, already-active case is short-circuited, so this never blocks loading another skill.

    Past the soft request cap it also neutralizes ANY ``load_capability`` (active or not):
    exploration is closed once :class:`EnforceSoftLimit` withdraws the exploration tools, so loading
    a new skill is pointless — and since ``load_capability`` is framework-managed (re-added outside
    ``prepare_tools``), this is what keeps a capped model from looping on it. Every agent has a
    soft limit (``soft_request_limit`` is required and at least 1).
    """

    soft_request_limit: int
    id: str | None = "guard_redundant_capability_loads"

    def _capped(self, ctx: RunContext[Any]) -> bool:
        return int(getattr(ctx.usage, "requests", 0)) >= self.soft_request_limit

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: Any,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        if call.tool_name == _LOAD_CAPABILITY_TOOL:
            requested = args.get("id") if isinstance(args, dict) else None
            if isinstance(requested, str) and (
                requested in ctx.active_capability_ids or self._capped(ctx)
            ):
                # Already active, OR past the soft cap where exploration is closed: return the shape
                # a successful load does, without invoking the core loader (which would raise the
                # fatal "already active" ModelRetry, or load a skill that can no longer be used).
                # The skill's instructions/tools are either already in context or moot now.
                return ToolReturn(
                    return_value={
                        "message": (
                            f"Capability {requested!r} is already active; its instructions and "
                            "tools are available. Continue with the task."
                        )
                    }
                )
        return await handler(args)


# What the model sees when a workspace helper stalls (see SurfaceWorkspaceStalls).
WORKSPACE_STALL_FAILURE = (
    "The sandbox stalled while starting or reaping a helper process for this command (the host is "
    "likely under load), so the call was abandoned and any job it started was stopped. Nothing is "
    "wrong with the command itself: re-run it. Run one test or build command at a time (not "
    "several shell calls at once, not in the background) to avoid it."
)


class SurfaceWorkspaceStalls(AbstractCapability[Any]):
    """Turn a bare workspace grace-period ``TimeoutError`` into a failed tool call, not a dead turn.

    pydantic-ai's ``LocalWorkspace`` bounds every subprocess spawn (5s) and reap (2s) and, when one
    stalls, raises a BARE ``TimeoutError`` ("local workspace subprocess operation exceeded its grace
    period"). The shell tools' ``@recoverable`` policy only converts ``WorkspaceError`` (a real
    command timeout is ``WorkspaceTimeoutError``), ``PermissionError`` and a few errnos, and
    pydantic-ai feeds only ``ModelRetry``/``ToolFailed`` back to the model, so the bare error
    escapes and aborts the whole turn. A long foreground command makes this likely: the harness
    polls the detached job through many short-lived helper processes, and under load (concurrent
    shell calls in one turn, several turns at once) one of them misses the bound.

    The stall is transient and the model can recover (re-run the command), so this reports it as
    ``ToolFailed`` with :data:`WORKSPACE_STALL_FAILURE`. ``ToolFailed``, not ``ModelRetry``: it
    does not consume ``tool_retries``, so a burst of stalls cannot exhaust the cap and kill the
    turn (the request limit still bounds the run). A ``WorkspaceError`` (incl.
    ``WorkspaceTimeoutError``) never reaches here as a bare timeout and is re-raised untouched, as
    is every other exception.
    """

    id: str | None = "surface_workspace_stalls"

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: Any,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        try:
            return await handler(args)
        except TimeoutError as exc:
            if isinstance(exc, WorkspaceError):
                raise
            raise ToolFailed(WORKSPACE_STALL_FAILURE) from exc


@dataclass(kw_only=True)
class EnforceSoftLimit(AbstractCapability[Any]):
    """Push the model to finalize once the run passes ``soft_request_limit`` requests.

    ``WarnNearLimits`` only *asks* the model to wrap up, and a thrashing model ignores it. Once
    ``ctx.usage.requests >= soft_request_limit`` this capability ``prepare_tools`` drops **every**
    function tool (read/search/context/skills — all exploration), and injects a request-scoped
    :data:`_FINALIZE_NOTICE` telling the model exploration is closed and to emit its output now.
    With structured output produced via ``PromptedOutput`` (the schema is in the prompt), the
    model's only useful move once the tools are gone is to emit the structured JSON reply —
    there is no output *tool* to force, so nothing to pin (a forced ``tool_choice`` is also
    rejected by some providers' Claude backends). :class:`GuardRedundantCapabilityLoads`
    neutralizes a capped ``load_capability``, so a retry storm on it stays structurally prevented.

    Uses ``ctx.usage.requests`` (the same counter ``WarnNearLimits`` keys off) so the two agree.
    Every agent has a soft limit (``soft_request_limit`` is required and at least 1); on a tool-less
    turn there is nothing to withdraw, so this stays inert.
    """

    soft_request_limit: int
    id: str | None = "enforce_soft_limit"

    def _capped(self, ctx: RunContext[Any]) -> bool:
        return int(getattr(ctx.usage, "requests", 0)) >= self.soft_request_limit

    async def prepare_tools(
        self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        if not self._capped(ctx) or not tool_defs:
            return tool_defs
        # Withdraw every exploration tool and tell the model why; with the tools gone and the output
        # schema already in the prompt (PromptedOutput), its only useful move is to emit the output.
        ctx.enqueue(SystemPromptPart(_FINALIZE_NOTICE, scope="request"))
        return []


@dataclass
class WithdrawOrphanReadBack(AbstractCapability[Any]):
    """Withdraw ``ToolOutputLimits``' ``read_tool_result`` while it is the agent's only tool.

    The read-back tool pages spilled tool returns; with no other tool there is nothing to spill,
    so offering it alone would turn a tool-less agent (the judge) into one with a tool. Once the
    agent has any other function tool, every tool passes through unchanged.
    """

    id: str | None = "withdraw_orphan_read_back"

    async def prepare_tools(
        self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        if all(t.tool_kind == READ_TOOL_RESULT_KIND.id for t in tool_defs):
            return []
        return tool_defs


# Fraction of the model's input window at which history is compacted. Leaves headroom below the
# provider's hard ceiling for the reply and for the kept tool pairs: 0.75 of 1M still uses most of
# the window while landing well under the provider's hard limit.
_COMPACTION_SAFETY_FRACTION = 0.75
# Floor for the compaction target, so a tiny window can't set a target that compacts on every
# request (which would thrash the prompt cache).
_MIN_COMPACTION_TOKENS = 20_000
# Fraction of the model's input window over which a SINGLE tool return is spilled to a file instead
# of kept inline. A single return has no business occupying more than a quarter of the window; past
# that it crowds out history and can, on its own, overflow the next request.
_TOOL_OUTPUT_FRACTION = 0.25
# Floor for the per-return spill trigger, so a tiny window can't set a trigger that spills ordinary
# small returns (which would churn the store and bury useful results behind handles).
_MIN_TOOL_OUTPUT_CAP_TOKENS = 20_000
# Preview kept inline when a return is spilled: enough for the model to see what the result was and
# decide whether to read it back, without re-bloating the prompt with the whole payload.
_SPILL_PREVIEW_CHARS = 2_000
# Hard character ceiling for the truncate FALLBACK (used only when the store refuses the spill, e.g.
# a read-only workspace). Lossy, but keeps the turn alive; the spill path above is the normal one.
_TRUNCATE_FALLBACK_CHARS = 8_000


def _tool_output_limits(cap_tokens: int) -> ToolOutputLimits:
    """Reduce an oversized tool return once, at emission, so it never re-bloats later requests.

    The failure this prevents: a single large search/read result returned ~780k tokens, which
    persisted in history and made the next request 1.6M tokens — past the provider's hard ceiling,
    killing the turn (the model/fallback ``tool_choice`` 400s were secondary; the context overflow
    was the real cause). ``ClearToolResults`` cannot catch this: it trims the OLDEST results, but
    one oversized NEWEST return busts the window on the very request that carries it.

    Spill-then-truncate: the full payload is written to a file (keyed by run + tool-call id) and the
    model gets a preview plus a ``read_tool_result`` handle to page it back on demand (lossless);
    only if no store accepts the write does it fall back to a bounded head/tail truncation (lossy,
    but the turn survives). Spills go to an explicit :class:`LocalFileStore` rather than the default
    workspace store because some turns have no writable workspace: the planner and review turns run
    READ-ONLY, where the default ``WorkspaceStore`` would hard-fail ``before_run`` or be unwritable.
    ``LocalFileStore`` writes under ``$TMPDIR`` (the sandbox scratch dir, the one writable path in
    every turn) and degrades to the truncate fallback on any write error.

    ``over_tokens=True`` measures size in tokens (offline ~4-char heuristic, no network) so the
    trigger speaks the same units as the rest of the budget stack.
    """
    return ToolOutputLimits(
        bands=[
            Band(
                over=cap_tokens,
                action=Spill(
                    preview_chars=_SPILL_PREVIEW_CHARS,
                    then=Truncate(max_chars=_TRUNCATE_FALLBACK_CHARS),
                ),
            )
        ],
        over_tokens=True,
        # Keep spills on this host under $TMPDIR (= the sandbox scratch dir). Avoids the
        # workspace-store requirement that would hard-fail the no-workspace compose turn.
        store=LocalFileStore(),
    )


# Call/return pairs ClearToolResults keeps un-blanked (large file reads make each pair big).
_CLEAR_KEEP_PAIRS = 3
# Don't compact for less than this reclaim: avoids rewriting (and cache-busting) the history for a
# trivial gain right at the target boundary.
_MIN_CLEAR_TOKENS = 2000
# Recent messages SummarizingCompaction keeps verbatim (everything older is summarized). Kept
# generous so the model always has the live working set in full; only genuinely old context is
# summarized. Kept modest (not generous): TieredCompaction bypasses this tier's own trigger, so a
# too-large verbatim suffix can, on its own, exceed the compaction target — and because summarizing
# only touches OLDER messages, it could then never reach target and would re-run the costly summary
# every request. A small suffix, together with ToolOutputLimits capping any single return at
# 0.25*window, keeps the retained tail well under a ~0.75*window target in realistic histories.
_SUMMARIZE_KEEP_MESSAGES = 16


def model_window(model: Model) -> int:
    """``model``'s input window: pydantic-ai's resolution, else ``DEFAULT_CONTEXT_WINDOW``.

    ``resolve_context_window`` reads the model's profile (including a ``profile=`` override), then
    the local genai-prices dataset; an unknown model falls back to the harness default (200K).
    """
    return resolve_context_window(model) or DEFAULT_CONTEXT_WINDOW


def _build_compactor(*, target_tokens: int, summarize: bool) -> Any:
    """The compaction capability: a free clear pass, optionally escalating to summarization.

    When ``summarize`` is False the compactor is a lone ``ClearToolResults`` triggered at
    ``target_tokens`` (the cheap, cache-friendly behaviour the planner relies on). When True it is a
    ``TieredCompaction`` whose target is that same count: it runs ``ClearToolResults`` first and,
    only if the history still exceeds the target, escalates to ``SummarizingCompaction`` (which uses
    the turn's own model via ``ctx.model``, so no second model/credential crosses the sandbox
    boundary; its output budget is the provider's own max-output default). Each tier's own trigger
    is bypassed; the gate's target drives escalation.
    """
    if not summarize:
        return ClearToolResults(
            keep_pairs=_CLEAR_KEEP_PAIRS,
            min_clear_tokens=_MIN_CLEAR_TOKENS,
            max_tokens=target_tokens,
        )
    # Tier the free clear pass ahead of summarization, both gated at the same target. The tiers'
    # own triggers are bypassed by TieredCompaction, so give the inner clear an always-fire trigger
    # (max_tokens=1) and let the gate decide when to run and when to escalate.
    return TieredCompaction(
        tiers=[
            ClearToolResults(
                max_tokens=1, keep_pairs=_CLEAR_KEEP_PAIRS, min_clear_tokens=_MIN_CLEAR_TOKENS
            ),
            # No model= -> the summary call falls back to ctx.model, i.e. the turn's own (pricey)
            # model, e.g. Opus for implement/verify. Acceptable for now because this tier fires only
            # when the free clear pass can't get a genuinely-full history under target (rare). TODO:
            # thread a cheaper summarizer model (e.g. the configured [plan.reviewer].model) from
            # config -> payload -> here as SummarizingCompaction(model=...), so the worst case isn't
            # also the priciest.
            SummarizingCompaction(max_messages=1, keep_messages=_SUMMARIZE_KEEP_MESSAGES),
        ],
        target_tokens=target_tokens,
    )


def context_capabilities(
    *,
    model: Model,
    soft_request_limit: int,
    loop_window: int,
    loop_repeated_call_threshold: int,
    loop_repeated_result_threshold: int,
    summarize: bool = False,
) -> list[Any]:
    """The shared context- and budget-management capabilities, ordered cheap-first.

    ``ReportContextUsage`` is registered after the zero-cost compactors so its reading reflects the
    history the model will actually be sent. ``DetectLoops`` *nudges* on tight no-progress loops so
    the model can recover and still return a plan; :class:`EnforceSoftLimit` withdraws exploration
    tools at ``soft_request_limit`` as the hard backstop if it never does. The soft limit and the
    loop settings are required (every agent resolves them from config; there is no disabled
    state); the ``WarnNearLimits`` warnings are wired separately by ``AgentParams``.

    Every token budget derives from ``model``'s input window (:func:`model_window`: pydantic-ai's
    ``resolve_context_window`` -> profile -> genai-prices, else 200K), resolved here in the child:

    - the compaction target, ``0.75 * window`` (floored), at which the oldest tool results are
      cleared (and, with ``summarize``, older messages summarized);
    - the per-return cap, ``0.25 * window`` (floored), over which a SINGLE tool return is spilled
      to a file (keyed handle + preview) instead of kept inline — the only layer that bounds one
      oversized return;
    - the ``ReportContextUsage`` denominator, so fullness readings are against the real window.

    A gateway that reroutes to a smaller backend than the nominal window is handled with a
    pydantic-ai ``profile=`` override on the model, not a centaur setting.

    ``summarize`` adds a ``SummarizingCompaction`` tier behind the free ``ClearToolResults`` pass
    (both wrapped in a ``TieredCompaction`` gated at the same token target). When clearing the
    oldest tool results cannot get the history under target, the older messages are replaced with a
    model-written structured summary instead of being lost. The summary call uses the turn's own
    model (``ctx.model``), counts as a request, and rewrites the cached prefix, so it is reached
    only when the cheap clear pass is insufficient — a genuinely long session. Off by default (the
    planner path keeps the lone clear pass); the Coder builders in ``agents/implement/agent.py``
    (``_build``, shared by every coder stage, the reviewer and the verifier) opt in by passing
    ``summarize=True``.
    """
    window = model_window(model)
    compactor = _build_compactor(
        target_tokens=max(int(window * _COMPACTION_SAFETY_FRACTION), _MIN_COMPACTION_TOKENS),
        summarize=summarize,
    )
    tool_output_cap = max(int(window * _TOOL_OUTPUT_FRACTION), _MIN_TOOL_OUTPUT_CAP_TOKENS)
    caps: list[Any] = [
        # Turn a fixated re-load of an already-active skill into a no-op, so it can't burn the tool
        # retry cap and kill the turn (always on; zero-cost unless load_capability is re-called).
        # Past the soft cap it also neutralizes any load_capability (the framework-managed tool
        # EnforceSoftLimit can't withdraw).
        GuardRedundantCapabilityLoads(soft_request_limit=soft_request_limit),
        # Report a stalled workspace helper (a bare grace-period TimeoutError) as a failed tool
        # call the model can retry, instead of letting it abort the turn (inert for tool-less
        # turns).
        SurfaceWorkspaceStalls(),
        # Blank superseded whole-file reads whenever invoked (zero-cost, no trigger needed).
        DeduplicateFileReads(file_key=_file_read_key),
        # Compact once history passes the derived token target: clear the oldest tool results first
        # (free), escalating to a model-written summary only when that is not enough (see
        # _build_compactor).
        compactor,
        ReportContextUsage(context_window=window),
        # Bound a single oversized return at emission (spill-to-file + preview). The one layer that
        # catches a lone giant result before it busts the next request's window.
        _tool_output_limits(tool_output_cap),
        # Nudge on repeated no-progress actions (e.g. re-reading the same slice): a system prompt
        # asks the model to change approach, so it can recover and still return a plan. We do NOT
        # use action='error' — that kills the turn on first detection, yielding no plan at all (as
        # bad as the UsageLimitExceeded it was meant to prevent). EnforceSoftLimit below is the hard
        # backstop if the model ignores the nudge and keeps thrashing to the soft cap.
        DetectLoops(
            action="nudge",
            window=loop_window,
            repeated_call_threshold=loop_repeated_call_threshold,
            repeated_result_threshold=loop_repeated_result_threshold,
        ),
        EnforceSoftLimit(soft_request_limit=soft_request_limit),
    ]
    return caps


def record_context_usage(agent: Any) -> None:
    """Record each ``ReportContextUsage`` reading onto the active OTEL span, for Phoenix.

    ``ReportContextUsage`` only *emits* a ``ContextUsageMeasuredEvent``; nothing persists it. This
    subscribes the agent to that event and attaches each reading to the current span as a span
    event, so a turn's context-fullness trajectory (and whether it was context-bound) is visible in
    the trace. A no-op in practice when tracing is disabled — there is simply no recording span.

    Diagnostic: it also records ``budget.requests`` (``ctx.usage.requests``, the counter the soft
    cap and ``WarnNearLimits`` key off) and ``budget.run_step`` (the loop step), per request. These
    let a trace show whether the request counter tracks actual activity — i.e. why a soft-limit
    enforcement did or did not fire — without re-deriving it from span counts.
    """
    from opentelemetry import trace

    async def _record(ctx: RunContext[Any], event: ContextUsageMeasuredEvent) -> None:
        span = trace.get_current_span()
        span.add_event(
            "context_usage",
            attributes={
                "context.used_tokens": event.used_tokens,
                "context.window_tokens": event.window_tokens,
                "context.fraction": round(event.fraction, 4),
                "context.window_resolved": event.resolved,
                # Budget counters, for diagnosing soft-limit enforcement timing.
                "budget.requests": int(getattr(ctx.usage, "requests", -1)),
                "budget.run_step": int(getattr(ctx, "run_step", -1)),
            },
        )

    # ``agent`` is typed ``Any`` (planner and reflector differ in output type), so call the
    # registrar directly rather than as a decorator to keep the typed handler above intact.
    agent.on_event(ContextUsageMeasuredEvent)(_record)
