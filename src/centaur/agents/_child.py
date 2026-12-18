"""The shared lifecycle of one sandboxed agent child turn (the child side of the sandbox boundary).

Every ``agents/*/child.py`` runs the same turn: read the job from ``$CENTAUR_TURN_INPUT``, open
child-side OTel tracing, build its agent, run it, then write the structured output to
``$CENTAUR_TURN_RESULT`` and the model metrics to ``$CENTAUR_TURN_METRICS``, appending start/done
lines to ``$CENTAUR_TURN_PROGRESS``.
:func:`run_child_turn` owns that lifecycle; each child supplies only a ``build(job, tracing)``
callback returning a :class:`ChildTurn` (its agent, prompt, request limit and the
prior message history of THIS agent, if any). :func:`run_child_main` is the shared ``main()``.

The result payload is the output's ``model_dump()`` plus reserved keys the parent pops before
validation: ``_trace_id`` (when tracing produced one) and, for a history-carrying child
(``carry_history``), ``_message_history`` — the updated history of the one agent that ran. Each
agent's history is a separate per-call value; nothing here merges two agents' histories.

Transient model-provider errors are retried here, uniformly for every child: the agent's model is
wrapped in :class:`~centaur.agents.retry.TransientRetryModel` (the ``model=`` override of
``agent.run``), so one failed request is retried with the same messages and the turn keeps its
progress. This covers streamed requests too, which is how the implement/verify Coder stack makes
every model call: each attempt's stream is buffered to completion, so a failure at any point in it
(a mid-stream read timeout included) is retried and the agent only sees complete responses. The
wrapper is installed on every turn, ``model_attempts == 1`` included (one attempt, no retry), so
the wait metric is always recorded. The policy comes from the job's ``model``
budgets (``model_attempts``, ``model_backoff_seconds``) and its deadline from ``timeout_seconds``
minus a safety margin, so the last backoff never runs into the sandbox's kill.
The attempt count, last transient error type and longest wait for a stream event are written to
metrics.json (``model_attempts`` / ``model_retry_last_error`` / ``model_max_event_wait_seconds``)
on success and, best-effort, on failure. A failed turn also writes its captured messages
(``capture_run_messages``, carried history included, the same shape as a successful turn's
``all_messages_json()``) as ``messages``, so the parent records its transcript in messagelog;
that capture is best-effort and never masks the turn's own error.

Output-generation limits are observed here too, from THIS run's typed messages (never carried
history): any ``ModelResponse.finish_reason == 'length'`` (output truncated at ``max_tokens``,
including a truncated typed output pydantic-ai retried) records ``output_truncated`` plus a loud
warning, and a peak single-response output at or above 80% of the turn's ``max_tokens``
(:attr:`ChildTurn.max_tokens`, None = unknown, skipped) records a soft warning. On a failed turn
whose run was truncated, the signal is merged into metrics.json and a one-line cause is printed to
stderr (the parent's turn error) before the original exception re-raises. Telemetry only; capture
never fails the turn.

The budget is read STRICTLY from the payload ``model`` block (:func:`budget_kwargs`,
:func:`_retry_policy`): ``config.py`` is the single home for defaults, so a missing key fails the
turn with an error naming it rather than falling back to a child-side value. The request-count
soft-limit signal is recorded here too: a successful run whose ``usage().requests`` reaches the
turn's resolved soft limit (:attr:`ChildTurn.soft_request_limit`) writes ``soft_limit_hit: true``
to metrics.json; a run below it writes no such key. The output-limit signals never set it.

This module sits below every child: it imports no builder and no prompt module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic_ai import UsageLimits, capture_run_messages
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse
from pydantic_ai.models import Model

from centaur.agents.retry import ModelRetryPolicy, ModelRetryStats, TransientRetryModel
from centaur.agents.tracing import agent_tracing
from centaur.sandbox.turnpid import write_turn_pid
from centaur.toollog import OUTPUT_TRUNCATED_WARNING, metrics_from_usage

_log = logging.getLogger(__name__)

# The retry deadline stops short of the turn's wall clock by min(cap, fraction * timeout).
_DEADLINE_MARGIN_CAP = 60.0
_DEADLINE_MARGIN_FRACTION = 0.1


@dataclass
class ChildTurn:
    """What one child turn runs: built per job by the child's ``build`` callback."""

    agent: Any
    prompt: str
    request_limit: int
    # The resolved soft limit (payload ``soft_request_limit``): reaching it records soft_limit_hit.
    soft_request_limit: int
    # The prior message history of THIS agent (None on a first turn / history-less child).
    history: list[Any] | None = None
    # The turn's effective per-request output cap (``model.turn_max_tokens``); None = unknown.
    max_tokens: int | None = None


async def run_child_turn(
    *,
    run_name: str,
    start_stage: str,
    build: Callable[[dict[str, Any], Any], ChildTurn],
    carry_history: bool = False,
    start_note: str = "",
    done_note: str = "Returned structured output.",
    job: dict[str, Any] | None = None,
) -> int:
    """Run one sandboxed agent turn end to end; see the module docstring. Returns 0.

    ``job`` is the already-loaded :func:`load_job` payload when the child needed it to name the run;
    otherwise it is read here. An agent failure propagates (no result is written) for
    :func:`run_child_main` to map to exit 1; metrics and progress are best-effort and never change
    the outcome.
    """
    job = load_job() if job is None else job
    policy = _retry_policy(job)
    stats = ModelRetryStats()
    endpoint = os.environ.get("CENTAUR_OTLP_ENDPOINT") or None
    project = os.environ.get("CENTAUR_OTLP_PROJECT", "centaur")
    _progress(start_stage, start_note or f"{start_stage} started.")
    with agent_tracing(endpoint=endpoint, project_name=project, run_name=run_name) as tracing:
        turn = build(job, tracing)
        model = getattr(turn.agent, "model", None)
        override: dict[str, Any] = {}
        if isinstance(model, Model):
            override["model"] = TransientRetryModel(model, policy, stats)
        history_len = len(turn.history or [])
        with capture_run_messages() as captured:
            try:
                result = await turn.agent.run(
                    turn.prompt,
                    message_history=turn.history,
                    usage_limits=UsageLimits(request_limit=turn.request_limit),
                    **override,
                )
            except Exception:
                _write_retry_metrics(stats)
                _note_failed_truncation(captured, history_len)
                _write_failed_messages(captured)
                raise
    payload = result.output.model_dump()
    if tracing.trace_id is not None:
        payload["_trace_id"] = tracing.trace_id
    if carry_history:
        payload["_message_history"] = _dump_message_history(result)
    Path(os.environ["CENTAUR_TURN_RESULT"]).write_text(json.dumps(payload), encoding="utf-8")
    _write_metrics(
        result,
        max_tokens=turn.max_tokens,
        history_len=history_len,
        soft_request_limit=turn.soft_request_limit,
    )
    _write_retry_metrics(stats)
    _progress(f"{start_stage}_done", done_note)
    return 0


def _model_value(job: dict[str, Any], key: str) -> Any:
    """``job["model"][key]``, strictly: a missing key raises naming it (no child-side fallback)."""
    model = job.get("model") or {}
    if key not in model:
        raise ValueError(f"turn payload 'model' block is missing {key!r}")
    return model[key]


# The payload budget keys every agent builder takes (the AgentParams budget fields).
_BUDGET_KEYS = (
    "request_limit",
    "soft_request_limit",
    "warning_start",
    "tool_retries",
    "loop_window",
    "loop_repeated_call_threshold",
    "loop_repeated_result_threshold",
)


def budget_kwargs(job: dict[str, Any]) -> dict[str, int]:
    """The turn's request budget + loop settings from the payload ``model`` block, read strictly.

    The parent resolves every value (``Settings.turn_budget``); a missing key raises
    ``ValueError`` naming it, which :func:`run_child_main` turns into a failed turn.
    """
    return {key: int(_model_value(job, key)) for key in _BUDGET_KEYS}


def _retry_policy(job: dict[str, Any]) -> ModelRetryPolicy:
    """The turn's transient-retry policy from the job's ``model`` budgets, read strictly.

    The deadline is the turn's ``timeout_seconds`` from now, less a safety margin, so a retry's
    sleep never outlasts the parent's wall-clock kill.
    """
    timeout = float(_model_value(job, "timeout_seconds"))
    margin = min(_DEADLINE_MARGIN_CAP, _DEADLINE_MARGIN_FRACTION * timeout)
    return ModelRetryPolicy(
        attempts=int(_model_value(job, "model_attempts")),
        backoff_seconds=float(_model_value(job, "model_backoff_seconds")),
        deadline=time.monotonic() + timeout - margin,
    )


def load_job() -> dict[str, Any]:
    """The turn's job: the parent-written ``$CENTAUR_TURN_INPUT`` JSON."""
    job: dict[str, Any] = json.loads(
        Path(os.environ["CENTAUR_TURN_INPUT"]).read_text(encoding="utf-8")
    )
    return job


def run_child_main(run: Callable[[], Coroutine[Any, Any, int]], label: str = "agent") -> int:
    """The shared child ``main()``: run the turn; any exception -> stderr + exit 1.

    The parent inspects the exit code + stderr + result.json. The entrypoint's pid is recorded
    first (:func:`~centaur.sandbox.turnpid.write_turn_pid`), before any turn code runs, so the
    parent can kill the turn's process group afterwards.
    """
    write_turn_pid()
    try:
        return asyncio.run(run())
    except Exception as exc:  # the parent inspects exit code + stderr + result.json
        print(f"{label} turn failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _progress(stage: str, note: str) -> None:
    path = os.environ.get("CENTAUR_TURN_PROGRESS")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"stage": stage, "note": note}) + "\n")
            handle.flush()
    except OSError:
        pass


def _merge_metrics(what: str, updates: Callable[[dict[str, Any]], None]) -> None:
    """Read metrics.json (if any), apply ``updates`` to it in place, and write it back.

    Best-effort: any failure (including in ``updates``) is logged under ``what`` and never fails
    the turn or masks its real error.
    """
    path = os.environ.get("CENTAUR_TURN_METRICS")
    if not path:
        return
    try:
        target = Path(path)
        metrics: dict[str, Any] = {}
        if target.is_file():
            loaded = json.loads(target.read_text(encoding="utf-8"))
            metrics = loaded if isinstance(loaded, dict) else {}
        updates(metrics)
        target.write_text(json.dumps(metrics, default=str), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - best-effort; the turn's own outcome stands
        _log.warning("%s capture failed: %s: %s", what, type(exc).__name__, exc)


def _write_retry_metrics(stats: ModelRetryStats) -> None:
    """Merge the retry activity into metrics.json: ``model_attempts`` / ``model_retry_last_error``
    and, for a turn that streamed, ``model_max_event_wait_seconds`` (rounded to milliseconds).

    Called after :func:`_write_metrics` on success, and alone on a failed turn (no usage metrics
    then). Best-effort (see :func:`_merge_metrics`).
    """
    if stats.attempts == 0:
        return

    def update(metrics: dict[str, Any]) -> None:
        metrics["model_attempts"] = stats.attempts
        metrics["model_retry_last_error"] = stats.last_error
        if stats.max_event_wait is not None:
            metrics["model_max_event_wait_seconds"] = round(stats.max_event_wait, 3)

    _merge_metrics("retry metrics", update)


def _write_failed_messages(captured: list[Any]) -> None:
    """On a failed turn, merge its captured messages into metrics.json as ``messages``.

    ``captured`` is the ``capture_run_messages`` list (carried history included), serialized in
    the same JSON shape as a successful turn's ``all_messages_json()``, so the parent records it as
    the failed turn's messagelog rows. Best-effort (see :func:`_merge_metrics`).
    """

    def update(metrics: dict[str, Any]) -> None:
        metrics["messages"] = json.loads(ModelMessagesTypeAdapter.dump_json(list(captured)))

    _merge_metrics("failed-turn messages", update)


def _output_signals(messages: list[Any]) -> tuple[bool, int | None]:
    """``(truncated, peak_output_tokens)`` over a run's messages. Neutral on any shape surprise.

    ``truncated``: ANY ``ModelResponse`` ended ``finish_reason == 'length'`` (not just the terminal
    one: a truncated typed output is retried, so the run usually ends ``'stop'``). The peak is the
    largest single-response ``usage.output_tokens`` — the per-request ``max_tokens`` is compared to
    one response, never the run's cumulative sum. None when no response carries usage.
    """
    try:
        responses = [m for m in messages if isinstance(m, ModelResponse)]
        truncated = any(r.finish_reason == "length" for r in responses)
        outputs = [
            out
            for r in responses
            if isinstance(out := getattr(r.usage, "output_tokens", None), int) and out > 0
        ]
        return truncated, max(outputs) if outputs else None
    except Exception:  # noqa: BLE001 - signal capture must never fail the turn
        return False, None


def _run_messages(result: Any, history_len: int) -> list[Any]:
    """THIS run's messages: ``new_messages()``, else ``all_messages()`` past the carried history."""
    new = getattr(result, "new_messages", None)
    if callable(new):
        return list(new())
    return list(result.all_messages())[history_len:]


def _note_failed_truncation(captured: list[Any], history_len: int) -> None:
    """On a failed turn whose run was truncated, record it and name the cause on stderr.

    The parent's turn error is the child's stderr, so the one-line note attributes the failure to
    the ``max_tokens`` cliff rather than a bare validation error. ``captured`` is the
    ``capture_run_messages`` list (carried history included), sliced to THIS run. Best-effort: a
    failure here is logged and never masks the real exception.
    """
    try:
        truncated, _peak = _output_signals(list(captured)[history_len:])
        if not truncated:
            return
        print(OUTPUT_TRUNCATED_WARNING, file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - best-effort; the turn's own error stands
        _log.warning("truncation capture failed: %s: %s", type(exc).__name__, exc)
        return

    def update(metrics: dict[str, Any]) -> None:
        warnings = metrics.get("warnings")
        warnings = list(warnings) if isinstance(warnings, list) else []
        if OUTPUT_TRUNCATED_WARNING not in warnings:
            warnings.append(OUTPUT_TRUNCATED_WARNING)
        metrics["warnings"] = warnings
        metrics["output_truncated"] = True

    _merge_metrics("truncation", update)


def _write_metrics(
    result: Any, *, max_tokens: int | None, history_len: int, soft_request_limit: int
) -> None:
    """Write this turn's model metrics for the parent's toollog. Best-effort; never fails the turn.

    Captured here from the typed pydantic-ai run object, the authoritative source, rather than
    reconstructed later from spans: the usage counts become the parent's ``turnlog`` columns and
    ``messages`` (the serialized history) its ``messagelog`` rows. ``messages`` is the RAW
    prompt/response history; the parent persists it only when the operator opts in via
    ``[toollog] message_retention_days`` above 0 — see ``toollog``.

    The output-limit signals (``output_truncated`` + the truncation / soft size warnings) are read
    from THIS run's messages only (``new_messages()``, else ``all_messages()[history_len:]``), so a
    carried history never re-flags a past turn; ``max_tokens`` is the turn's per-request cap.

    The request-count signal is separate: ``soft_limit_hit`` is set when the run's typed
    ``usage().requests`` (the counter ``EnforceSoftLimit`` keys off) reaches ``soft_request_limit``,
    and left absent otherwise.
    """
    path = os.environ.get("CENTAUR_TURN_METRICS")
    if not path:
        return
    try:
        try:
            truncated, peak = _output_signals(_run_messages(result, history_len))
        except Exception:  # noqa: BLE001 - the signals are a bonus; usage metrics still land
            truncated, peak = False, None
        usage = result.usage()
        if peak is None:  # no per-response usage: the run total is the best available numerator
            total = getattr(usage, "output_tokens", None)
            peak = total if isinstance(total, int) and total > 0 else None
        metrics = metrics_from_usage(
            usage, truncated=truncated, peak_output_tokens=peak, max_tokens=max_tokens
        )
        requests = getattr(usage, "requests", None)
        if isinstance(requests, int) and requests >= soft_request_limit:
            metrics["soft_limit_hit"] = True
        try:
            metrics["messages"] = json.loads(result.all_messages_json())
        except Exception:  # noqa: BLE001 - messages are a bonus; never fail the turn over them
            metrics["messages"] = None
        Path(path).write_text(json.dumps(metrics, default=str), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - metrics are best-effort, must not fail the turn
        print(f"metrics capture failed: {type(exc).__name__}: {exc}", file=sys.stderr)


def _load_message_history(raw: Any) -> list[Any] | None:
    """Parse the prior message history the parent carried across turns, or None on the first turn.

    The parent stores each agent's history as the JSON ``all_messages_json()`` produced and hands it
    straight back; ``ModelMessagesTypeAdapter`` validates it to typed messages for the run.
    Best-effort: a missing/invalid blob is treated as no history, never a turn failure.
    """
    if not raw:
        return None
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        return list(ModelMessagesTypeAdapter.validate_python(data))
    except Exception as exc:  # noqa: BLE001 - history is best-effort; a bad blob just starts fresh
        print(f"message-history load failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def _dump_message_history(result: Any) -> str | None:
    """This turn's message history as JSON for the parent to persist. Best-effort (None on fail)."""
    try:
        return str(result.all_messages_json().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - never fail the turn over history capture
        print(f"message-history dump failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None
