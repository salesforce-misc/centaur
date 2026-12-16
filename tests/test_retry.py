"""The provider-agnostic transient-retry layer (``centaur.agents.retry``)."""

from __future__ import annotations

import json
from typing import Any, cast

import httpx2
import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.models.openai import OpenAIChatModel

from centaur.agents import retry
from centaur.agents.model import ModelTurnConfig, build_model


class _Answer(BaseModel):
    answer: int


# --- transient-retry layer: TransientRetryModel --------------------------------------------------
#
# One bounded, jittered exponential-backoff retry layer around a SINGLE model request (so a turn's
# accumulated messages are never lost). Contract pinned here:
#   retry.ModelRetryPolicy(attempts, backoff_seconds, deadline)  # deadline: monotonic or None
#   retry.ModelRetryStats()                                     # .attempts == 0, .last_error None
#   retry.is_transient(exc) -> bool
#   retry.TransientRetryModel(wrapped, policy, stats)           # a pydantic-ai WrapperModel
#   retry._sleep (async) / retry._uniform(a, b) / retry._MAX_BACKOFF — looked up at call time
#   delay(n) = min(backoff * 2**(n-1), _MAX_BACKOFF) * _uniform(0.5, 1.0)


def _http(status: int) -> Exception:
    from pydantic_ai.exceptions import ModelHTTPError

    return ModelHTTPError(status, "m")


def _validation_error() -> Exception:
    from pydantic import ValidationError

    try:
        _Answer.model_validate({"answer": "not-an-int"})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


def _chained(cause: BaseException) -> Exception:
    from pydantic_ai.exceptions import ModelAPIError

    err = ModelAPIError("m", "wrapped transport failure")
    err.__cause__ = cause
    return err


def _transient_errors() -> list[tuple[str, Exception]]:
    import openai
    from pydantic_ai.exceptions import ModelConnectionError, ModelTimeoutError

    request = httpx2.Request("POST", "https://retry.example/v1/chat/completions")
    return [
        *[(f"http-{s}", _http(s)) for s in (408, 429, 500, 502, 503, 504)],
        ("model-timeout", ModelTimeoutError("m", "timed out")),
        ("model-connection", ModelConnectionError("m", "connection reset")),
        ("openai-connection", openai.APIConnectionError(request=request)),
        ("openai-timeout", openai.APITimeoutError(request=request)),
        ("httpx-connect", httpx2.ConnectError("refused")),
        ("chained-openai-connection", _chained(openai.APIConnectionError(request=request))),
        ("chained-httpx-transport", _chained(httpx2.ReadError("reset"))),
    ]


def _non_transient_errors() -> list[tuple[str, Exception]]:
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    return [
        *[(f"http-{s}", _http(s)) for s in (400, 401, 403, 404, 409, 422)],
        ("unexpected-model-behavior", UnexpectedModelBehavior("bad output")),
        ("validation-error", _validation_error()),
        ("value-error", ValueError("not a model error")),
    ]


_TRANSIENT = _transient_errors()
_NON_TRANSIENT = _non_transient_errors()


class _Scripted:
    """A FunctionModel body that raises the scripted errors in order, then answers."""

    def __init__(self, errors: list[Exception], *, always: Exception | None = None) -> None:
        self.errors = list(errors)
        self.always = always
        self.calls: list[list[Any]] = []

    def __call__(self, messages: list[Any], _info: Any) -> Any:
        from pydantic_ai.messages import ModelResponse, TextPart

        self.calls.append(list(messages))
        if self.always is not None:
            raise self.always
        if self.errors:
            raise self.errors.pop(0)
        return ModelResponse(parts=[TextPart(json.dumps({"answer": 42}))])


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Patch the retry layer's sleep (records delays, never sleeps) and pin jitter to 1.0."""
    recorded: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        recorded.append(delay)

    monkeypatch.setattr(retry, "_sleep", _fake_sleep, raising=False)
    monkeypatch.setattr(retry, "_uniform", lambda _a, b: b, raising=False)
    return recorded


def _retrying(
    script: _Scripted, *, attempts: int = 4, backoff: float = 1.0, deadline: float | None = None
) -> tuple[Any, Any]:
    from pydantic_ai.models.function import FunctionModel

    stats = retry.ModelRetryStats()  # type: ignore[attr-defined]
    policy = retry.ModelRetryPolicy(  # type: ignore[attr-defined]
        attempts=attempts, backoff_seconds=backoff, deadline=deadline
    )
    model = retry.TransientRetryModel(FunctionModel(script), policy, stats)  # type: ignore[attr-defined]
    return model, stats


async def _request(model: Any) -> Any:
    from pydantic_ai.messages import ModelRequest, UserPromptPart
    from pydantic_ai.models import ModelRequestParameters

    messages = [ModelRequest(parts=[UserPromptPart(content="ACCUMULATED-MARK")])]
    return await model.request(messages, None, ModelRequestParameters())


def test_transient_retry_model_is_a_pydantic_ai_wrapper_model() -> None:
    from pydantic_ai.models.wrapper import WrapperModel

    model, _stats = _retrying(_Scripted([]))
    assert isinstance(model, WrapperModel)


async def test_transient_503_is_retried_with_identical_messages_and_recorded(
    sleeps: list[float],
) -> None:
    script = _Scripted([_http(503)])
    model, stats = _retrying(script)
    response = await _request(model)
    assert json.loads(response.parts[0].content) == {"answer": 42}
    # Only the one request is retried, with the SAME accumulated messages (no progress lost).
    assert len(script.calls) == 2
    assert script.calls[0] == script.calls[1]
    assert script.calls[0][0].parts[0].content == "ACCUMULATED-MARK"
    assert stats.attempts == 2
    assert stats.last_error == "ModelHTTPError"
    assert len(sleeps) == 1


async def test_success_on_the_first_try_records_one_attempt_and_no_error(
    sleeps: list[float],
) -> None:
    script = _Scripted([])
    model, stats = _retrying(script)
    await _request(model)
    assert len(script.calls) == 1
    assert stats.attempts == 1
    assert stats.last_error is None
    assert sleeps == []


@pytest.mark.parametrize("error", [e for _n, e in _TRANSIENT], ids=[n for n, _e in _TRANSIENT])
async def test_each_transient_error_is_retried(sleeps: list[float], error: Exception) -> None:
    assert retry.is_transient(error) is True  # type: ignore[attr-defined]
    script = _Scripted([error])
    model, stats = _retrying(script)
    await _request(model)
    assert len(script.calls) == 2
    assert stats.attempts == 2
    assert stats.last_error == type(error).__name__


@pytest.mark.parametrize(
    "error", [e for _n, e in _NON_TRANSIENT], ids=[n for n, _e in _NON_TRANSIENT]
)
async def test_each_non_transient_error_fails_fast_without_sleeping(
    sleeps: list[float], error: Exception
) -> None:
    assert retry.is_transient(error) is False  # type: ignore[attr-defined]
    script = _Scripted([], always=error)
    model, stats = _retrying(script)
    with pytest.raises(type(error)) as caught:
        await _request(model)
    assert caught.value is error
    assert len(script.calls) == 1
    assert stats.attempts == 1
    assert sleeps == []


async def test_model_retry_is_not_transient() -> None:
    # Tool-validation retries (ModelRetry / tool_retries) are a separate mechanism, never ours.
    from pydantic_ai import ModelRetry

    assert retry.is_transient(ModelRetry("fix the args")) is False  # type: ignore[attr-defined]


@pytest.mark.parametrize("attempts", [2, 3, 5])
async def test_always_transient_is_called_exactly_attempts_times_then_raises(
    sleeps: list[float], attempts: int
) -> None:
    error = _http(502)
    script = _Scripted([], always=error)
    model, stats = _retrying(script, attempts=attempts)
    with pytest.raises(type(error)) as caught:
        await _request(model)
    assert caught.value is error  # the last transient error propagates
    assert len(script.calls) == attempts
    assert stats.attempts == attempts
    assert stats.last_error == "ModelHTTPError"
    assert len(sleeps) == attempts - 1  # no sleep after the final attempt


@pytest.mark.parametrize("attempts", [0, 1])
async def test_attempts_zero_or_one_disables_retry(sleeps: list[float], attempts: int) -> None:
    script = _Scripted([], always=_http(503))
    model, stats = _retrying(script, attempts=attempts)
    with pytest.raises(Exception, match="503"):
        await _request(model)
    assert len(script.calls) == 1
    assert stats.attempts == 1
    assert sleeps == []


async def test_backoff_grows_exponentially_and_is_capped(sleeps: list[float]) -> None:
    cap = float(retry._MAX_BACKOFF)  # type: ignore[attr-defined]
    script = _Scripted([], always=_http(500))
    model, _stats = _retrying(script, attempts=10, backoff=1.0)
    with pytest.raises(Exception, match="500"):
        await _request(model)
    # Jitter pinned to its upper bound (1.0): the raw schedule min(1 * 2**(n-1), cap).
    expected = [min(2.0 ** (n - 1), cap) for n in range(1, 10)]
    assert sleeps == pytest.approx(expected)
    assert max(sleeps) <= cap


async def test_backoff_applies_jitter_in_half_to_full_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[float] = []
    bounds: list[tuple[float, float]] = []

    async def _fake_sleep(delay: float) -> None:
        recorded.append(delay)

    def _fake_uniform(a: float, b: float) -> float:
        bounds.append((a, b))
        return 0.5

    monkeypatch.setattr(retry, "_sleep", _fake_sleep, raising=False)
    monkeypatch.setattr(retry, "_uniform", _fake_uniform, raising=False)
    script = _Scripted([_http(503), _http(503), _http(503)])
    model, _stats = _retrying(script, attempts=4, backoff=2.0)
    await _request(model)
    assert bounds and all(b == (0.5, 1.0) for b in bounds)
    assert recorded == pytest.approx([1.0, 2.0, 4.0])  # 2*2**(n-1) * 0.5


async def test_deadline_stops_retrying_without_sleeping_even_with_attempts_left(
    sleeps: list[float],
) -> None:
    import time

    # The next backoff (>= 0.5 * 2s) would cross the deadline 0.2s from now: re-raise immediately.
    error = _http(503)
    script = _Scripted([], always=error)
    model, stats = _retrying(script, attempts=5, backoff=2.0, deadline=time.monotonic() + 0.2)
    with pytest.raises(type(error)) as caught:
        await _request(model)
    assert caught.value is error
    assert len(script.calls) == 1
    assert stats.attempts == 1
    assert stats.last_error == "ModelHTTPError"
    assert sleeps == []


async def test_deadline_in_the_future_still_allows_retries(sleeps: list[float]) -> None:
    import time

    script = _Scripted([_http(503)])
    model, stats = _retrying(script, attempts=3, backoff=0.1, deadline=time.monotonic() + 3600)
    await _request(model)
    assert stats.attempts == 2


# --- single retry layer: the SDK's own retries are off ------------------------------------------


def _completion(model_id: str) -> dict[str, Any]:
    return {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps({"answer": 42})},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


@pytest.mark.parametrize("model_id", ["claude-sonnet-5-5", "gpt-5"])
async def test_end_to_end_503_then_200_is_retried_once_by_the_wrapper(
    sleeps: list[float], model_id: str
) -> None:
    hits: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        hits.append(json.loads(request.content))
        if len(hits) == 1:
            return httpx2.Response(503, json={"error": {"message": "overloaded"}})
        return httpx2.Response(200, json=_completion(model_id))

    model = cast(
        "OpenAIChatModel",
        build_model(
            ModelTurnConfig(model_id=model_id, backend="gateway"),
            api_key="key",
            base_url="https://retry.example/v1",
        ),
    )
    model.client._client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    agent = Agent(model, output_type=PromptedOutput(_Answer), instructions="Be precise.")
    stats = retry.ModelRetryStats()  # type: ignore[attr-defined]
    policy = retry.ModelRetryPolicy(  # type: ignore[attr-defined]
        attempts=3, backoff_seconds=0.1, deadline=None
    )
    result = await agent.run(
        "What is the answer?",
        model=retry.TransientRetryModel(model, policy, stats),  # type: ignore[attr-defined]
    )
    assert result.output == _Answer(answer=42)
    # Exactly two HTTP requests: the SDK made no retries of its own, ours made one.
    assert len(hits) == 2
    assert hits[0]["messages"] == hits[1]["messages"]
    assert stats.attempts == 2
    assert stats.last_error is not None
    assert len(sleeps) == 1


# --- streamed requests: buffered per attempt, retried at any point in the stream ----------------
#
# Agents with tool-heavy capabilities (the implement/verify Coder stack) make every model call via
# request_stream, so a request()-only retry left the longest streamed turns unprotected against a
# transient gateway error or mid-stream read timeout. Contract pinned here:
#   - each attempt reads the wrapped stream to completion before anything reaches the caller
#   - a transient failure at ANY point (opening, before the first event, mid-stream) is retried
#   - the caller sees only the successful attempt's events, once (no duplicated output)
#   - a non-transient failure at any point fails fast, without sleeping
#   - stats.max_event_wait = longest gap between events (first gap from the request send)
#   - a status-less transient category (how an in-stream provider error arrives) is transient


def _category(kind: str) -> Exception:
    from pydantic_ai import exceptions as exc

    cls = {
        "unavailable": exc.ModelUnavailableError,
        "overloaded": exc.ModelOverloadedError,
        "server": exc.ModelServerError,
        "rate-limit": exc.ModelRateLimitError,
    }[kind]
    return cast("Exception", cls("m", f"{kind} reported inside the stream", in_stream=True))


@pytest.mark.parametrize("kind", ["unavailable", "overloaded", "server", "rate-limit"])
def test_status_less_transient_categories_are_transient(kind: str) -> None:
    from pydantic_ai.exceptions import ModelHTTPError

    error = _category(kind)
    assert not isinstance(error, ModelHTTPError)
    assert retry.is_transient(error) is True  # type: ignore[attr-defined]


def test_status_less_non_transient_categories_still_fail_fast() -> None:
    from pydantic_ai import exceptions as exc

    for error in (
        exc.ModelQuotaExceededError("m", "quota"),
        exc.ModelRequestRejectedError("m", "rejected"),
        exc.ModelAuthenticationError("m", "auth"),
    ):
        assert retry.is_transient(error) is False  # type: ignore[attr-defined]


class _StreamScript:
    """A FunctionModel stream body: per attempt, fail before any output, fail mid-stream, or stream.

    Each entry is ``("before", exc)`` (fail before the first chunk), ``("after", exc)`` (yield one
    chunk, then fail) or ``("ok", None)`` (stream the whole answer in several chunks).
    ``first_delay`` is a REAL wait (seconds) before each attempt's first chunk.
    """

    CHUNKS = ('{"ans', 'wer": ', "42}")

    def __init__(
        self, attempts: list[tuple[str, Exception | None]], *, first_delay: float = 0.0
    ) -> None:
        self.attempts = list(attempts)
        self.first_delay = first_delay
        self.calls: list[list[Any]] = []

    def __call__(self, messages: list[Any], _info: Any) -> Any:
        import asyncio

        self.calls.append(list(messages))
        mode, error = self.attempts.pop(0) if self.attempts else ("ok", None)

        async def body() -> Any:
            if self.first_delay:
                await asyncio.sleep(self.first_delay)
            if mode == "before":
                assert error is not None
                raise error
            for i, chunk in enumerate(self.CHUNKS):
                if mode == "after" and i == 1:
                    assert error is not None
                    raise error
                yield chunk

        return body()


def _streaming(
    script: _StreamScript, *, attempts: int = 4, deadline: float | None = None
) -> tuple[Any, Any]:
    from pydantic_ai.models.function import FunctionModel

    stats = retry.ModelRetryStats()  # type: ignore[attr-defined]
    policy = retry.ModelRetryPolicy(  # type: ignore[attr-defined]
        attempts=attempts, backoff_seconds=1.0, deadline=deadline
    )
    model = retry.TransientRetryModel(  # type: ignore[attr-defined]
        FunctionModel(stream_function=script), policy, stats
    )
    return model, stats


async def _stream_text(model: Any) -> str:
    from pydantic_ai.messages import (
        ModelRequest,
        PartDeltaEvent,
        PartStartEvent,
        TextPart,
        TextPartDelta,
        UserPromptPart,
    )
    from pydantic_ai.models import ModelRequestParameters

    messages = [ModelRequest(parts=[UserPromptPart(content="ACCUMULATED-MARK")])]
    text = ""
    async with model.request_stream(messages, None, ModelRequestParameters()) as stream:
        async for event in stream:
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                text += event.part.content
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                text += event.delta.content_delta
    return text


async def test_stream_failing_before_its_first_event_is_retried_and_replayed_whole(
    sleeps: list[float],
) -> None:
    script = _StreamScript([("before", _http(503)), ("before", _category("unavailable"))])
    model, stats = _streaming(script)
    # The caller sees the WHOLE answer, first chunk included (the pulled first event is replayed).
    assert await _stream_text(model) == '{"answer": 42}'
    assert len(script.calls) == 3
    assert script.calls[0] == script.calls[1] == script.calls[2]
    assert stats.attempts == 3
    assert stats.last_error == "ModelUnavailableError"
    assert len(sleeps) == 2


@pytest.mark.parametrize(
    "error",
    ["unavailable", "timeout"],
    ids=["in-stream-unavailable", "read-timeout"],
)
async def test_stream_failing_after_its_first_event_is_retried_without_duplicating_output(
    sleeps: list[float], error: str
) -> None:
    from pydantic_ai.exceptions import ModelTimeoutError

    exc = _category("unavailable") if error == "unavailable" else ModelTimeoutError("m", "read")
    script = _StreamScript([("after", exc)])
    model, stats = _streaming(script)
    # The failed attempt's first chunk never reaches the caller: the answer appears exactly once.
    assert await _stream_text(model) == '{"answer": 42}'
    assert len(script.calls) == 2
    assert script.calls[0] == script.calls[1]
    assert script.calls[0][0].parts[0].content == "ACCUMULATED-MARK"
    assert stats.attempts == 2
    assert stats.last_error == type(exc).__name__
    assert len(sleeps) == 1


async def test_stream_mid_stream_failures_stop_at_the_attempt_cap(sleeps: list[float]) -> None:
    from pydantic_ai.exceptions import ModelUnavailableError

    error = _category("unavailable")
    script = _StreamScript([("after", error)] * 5)
    model, stats = _streaming(script, attempts=3)
    with pytest.raises(ModelUnavailableError) as caught:
        await _stream_text(model)
    assert caught.value is error
    assert len(script.calls) == 3
    assert stats.attempts == 3
    assert stats.last_error == "ModelUnavailableError"
    assert len(sleeps) == 2


async def test_stream_mid_stream_failure_respects_the_deadline(sleeps: list[float]) -> None:
    import time

    from pydantic_ai.exceptions import ModelUnavailableError

    # The next backoff (1s, jitter pinned to 1.0) would cross a deadline 0.2s away: raise, no sleep.
    script = _StreamScript([("after", _category("unavailable"))] * 5)
    model, stats = _streaming(script, attempts=5, deadline=time.monotonic() + 0.2)
    with pytest.raises(ModelUnavailableError):
        await _stream_text(model)
    assert len(script.calls) == 1
    assert stats.attempts == 1
    assert stats.last_error == "ModelUnavailableError"
    assert sleeps == []


@pytest.mark.parametrize("mode", ["before", "after"])
async def test_stream_non_transient_failure_at_any_point_fails_fast(
    sleeps: list[float], mode: str
) -> None:
    error = _http(400)
    script = _StreamScript([(mode, error)])
    model, stats = _streaming(script)
    with pytest.raises(type(error)) as caught:
        await _stream_text(model)
    assert caught.value is error
    assert len(script.calls) == 1
    assert stats.attempts == 1
    assert sleeps == []


async def test_stream_records_the_longest_event_wait_including_the_first(
    sleeps: list[float],
) -> None:
    # The only real wait is before the first chunk: it must be counted from the request send.
    script = _StreamScript([], first_delay=0.05)
    model, stats = _streaming(script)
    assert await _stream_text(model) == '{"answer": 42}'
    assert stats.max_event_wait is not None
    assert stats.max_event_wait >= 0.05


async def test_unstreamed_request_records_no_event_wait(sleeps: list[float]) -> None:
    model, stats = _retrying(_Scripted([]))
    await _request(model)
    assert stats.max_event_wait is None


async def test_stream_gives_up_after_the_attempt_cap(sleeps: list[float]) -> None:
    from pydantic_ai.exceptions import ModelHTTPError

    script = _StreamScript([("before", _http(503))] * 5)
    model, stats = _streaming(script, attempts=3)
    with pytest.raises(ModelHTTPError):
        await _stream_text(model)
    assert len(script.calls) == 3
    assert stats.attempts == 3
    assert len(sleeps) == 2


async def test_stream_success_on_the_first_try_records_one_attempt(sleeps: list[float]) -> None:
    script = _StreamScript([])
    model, stats = _streaming(script)
    assert await _stream_text(model) == '{"answer": 42}'
    assert stats.attempts == 1
    assert stats.last_error is None
    assert sleeps == []


async def test_agent_run_over_a_stream_retries_a_pre_output_failure(sleeps: list[float]) -> None:
    # End to end through agent.run: a capability stack that streams (like the implement Coder stack)
    # still gets its transient pre-output failure retried, and the structured output is intact.
    from pydantic_ai.capabilities import ProcessEventStream

    async def _drain(_ctx: Any, events: Any) -> None:
        async for _event in events:
            pass

    script = _StreamScript([("before", _category("unavailable"))])
    model, stats = _streaming(script)
    agent = Agent(
        model,
        output_type=PromptedOutput(_Answer),
        capabilities=[ProcessEventStream(_drain)],
    )
    result = await agent.run("What is the answer?")
    assert result.output == _Answer(answer=42)
    assert len(script.calls) == 2
    assert stats.attempts == 2
    assert len(sleeps) == 1


async def test_agent_run_over_a_stream_retries_a_mid_stream_failure_as_one_response(
    sleeps: list[float],
) -> None:
    # Through agent.run with a streaming capability: the failed attempt's partial output never
    # reaches the run, so its final response holds the answer once, in one text part.
    from pydantic_ai.capabilities import ProcessEventStream
    from pydantic_ai.messages import ModelResponse, TextPart

    async def _drain(_ctx: Any, events: Any) -> None:
        async for _event in events:
            pass

    script = _StreamScript([("after", _category("unavailable"))])
    model, stats = _streaming(script)
    agent = Agent(
        model,
        output_type=PromptedOutput(_Answer),
        capabilities=[ProcessEventStream(_drain)],
    )
    result = await agent.run("What is the answer?")
    assert result.output == _Answer(answer=42)
    assert len(script.calls) == 2
    assert stats.attempts == 2
    responses = [m for m in result.all_messages() if isinstance(m, ModelResponse)]
    assert len(responses) == 1
    texts = [p for p in responses[0].parts if isinstance(p, TextPart)]
    assert len(texts) == 1
    assert texts[0].content == '{"answer": 42}'


def test_implement_capability_stack_streams_its_model_calls(tmp_path: Any) -> None:
    # Guard for the gap this fixes: if the implement stack stops streaming, request_stream coverage
    # would silently become irrelevant; if it starts, request()-only retry would be a silent hole.
    import asyncio

    from pydantic_ai.capabilities import LocalWorkspace
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.models.wrapper import WrapperModel
    from pydantic_ai_harness import Coder, Planning

    calls: list[str] = []

    class _Spy(WrapperModel):
        async def request(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("request")
            return await self.wrapped.request(*args, **kwargs)

        def request_stream(self, *args: Any, **kwargs: Any) -> Any:
            calls.append("request_stream")
            return self.wrapped.request_stream(*args, **kwargs)

    agent = Agent(
        TestModel(call_tools=[]),
        capabilities=[LocalWorkspace(str(tmp_path)), Coder(sub_agents=False), Planning()],
    )
    asyncio.run(agent.run("hi", model=_Spy(TestModel(call_tools=[]))))
    assert calls and set(calls) == {"request_stream"}
