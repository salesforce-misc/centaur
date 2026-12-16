"""Provider-agnostic transient-error retry around a sandboxed turn's model.

Exactly one retry layer exists: :class:`TransientRetryModel`, a pydantic-ai ``WrapperModel`` that
``agents/_child.py`` installs around every sandboxed turn's model (the ``model=`` override of
``agent.run``), whatever provider class the child built (see :mod:`centaur.agents.model`). It
retries ONE model request with the SAME messages, so a turn's accumulated history and tool results
are never discarded (retrying ``agent.run`` would restart the turn). Only :func:`is_transient`
errors are retried: ``ModelHTTPError`` 408/429/500/502/503/504; the transient error CATEGORIES
(``ModelRateLimitError``, ``ModelUnavailableError`` incl. ``ModelOverloadedError``,
``ModelServerError``) with or without an HTTP status, which is how a provider's error reported
inside an open stream arrives; ``ModelConnectionError`` (incl. ``ModelTimeoutError``); and
openai/httpx2 connection or timeout errors, raw or chained. Everything else (other 4xx,
``ModelQuotaExceededError``, ``ModelRequestRejectedError``, ``UnexpectedModelBehavior``,
validation errors, ``ModelRetry``) fails fast. The delay before retry ``n`` is
``min(backoff * 2**(n-1), _MAX_BACKOFF) * uniform(0.5, 1.0)``; the loop stops at
``policy.attempts`` total attempts, or earlier when the next sleep would pass ``policy.deadline``
(derived from the turn's ``timeout_seconds``), so a stuck turn still times out.

Both request paths are covered. An agent with tool-heavy capabilities (the implement/verify
``Coder`` stack) makes every model call through ``request_stream``, not ``request``, so a
streaming-only retry gap would leave exactly the longest turns unprotected. A streamed request is
BUFFERED: each attempt reads the wrapped stream to completion inside the retry loop, so a transient
error at any point (opening the stream, before its first event, or partway through, e.g. a read
timeout after a stalled stream) is retried like any other. Only a complete response reaches the
agent, as a ``CompletedStreamedResponse`` replaying that attempt's events, so a retry never
duplicates output. The cost: the agent (and Phoenix's time to first chunk) sees each response only
once it is complete, and a stalled stream still waits out the SDK read timeout before its retry.
The same loop records :attr:`ModelRetryStats.max_event_wait`, the longest wait for a stream event
(the first one measured from when the request is sent), across every attempt; only gaps that end
in a received event count, never the time to an error. A read timeout is only safe above it.
This is separate from ``tool_retries`` / ``ModelRetry`` (pydantic-ai's tool-validation cap), which
never reach ``Model.request``. The child builds every provider SDK client with ``max_retries=0`` so
attempts never multiply and every attempt is visible in :class:`ModelRetryStats`.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Final

import httpx2
import openai
from pydantic_ai._run_context import RunContext
from pydantic_ai.exceptions import (
    ModelConnectionError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, ModelResponseStreamEvent
from pydantic_ai.models import (
    CompletedStreamedResponse,
    Model,
    ModelRequestParameters,
    StreamedResponse,
)
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

# HTTP statuses worth retrying unchanged; any other 4xx/5xx fails fast.
TRANSIENT_STATUS_CODES: Final = frozenset({408, 429, 500, 502, 503, 504})
# Errors that are transient by type: pydantic-ai's transient error categories, with or without an
# HTTP status (a status-less one is how an error reported inside an open stream arrives, e.g. a
# gateway 503 "upstream connect error"), and raw transport errors (openai.APITimeoutError
# subclasses APIConnectionError). ModelOverloadedError subclasses ModelUnavailableError.
_TRANSIENT_TYPES: Final = (
    ModelRateLimitError,
    ModelUnavailableError,
    ModelServerError,
    ModelConnectionError,
    openai.APIConnectionError,
    httpx2.TransportError,
)
# Cap on a single backoff sleep, in seconds (before jitter).
_MAX_BACKOFF = 30.0
# Indirections looked up at call time so tests never really sleep / can pin the jitter.
_sleep = asyncio.sleep
_uniform = random.uniform
_clock = time.monotonic


@dataclass(frozen=True)
class ModelRetryPolicy:
    """Transient-retry bounds for one turn: total attempts per request (the first included; 0 or 1
    = no retry), the backoff base in seconds, and a ``time.monotonic()`` deadline (None = none)."""

    attempts: int
    backoff_seconds: float
    deadline: float | None


@dataclass
class ModelRetryStats:
    """Retry activity of one turn: the most attempts any single request needed (0 = no request
    made, 1 = never retried), the class name of the last transient error seen, and the longest
    wait in seconds for a stream event (None = no streamed event seen)."""

    attempts: int = 0
    last_error: str | None = None
    max_event_wait: float | None = None


def _is_transient_one(exc: BaseException) -> bool:
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in TRANSIENT_STATUS_CODES
    return isinstance(exc, _TRANSIENT_TYPES)


def is_transient(exc: BaseException) -> bool:
    """Whether ``exc`` is a transient model-provider failure worth retrying unchanged.

    An HTTP error is classified by its status alone; any other error is transient when it, or an
    error in its ``__cause__``/``__context__`` chain, is a connection/timeout error.
    """
    if isinstance(exc, ModelHTTPError):
        return _is_transient_one(exc)
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if _is_transient_one(current):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


class TransientRetryModel(WrapperModel):
    """Retries one model request on a transient error, with bounded jittered exponential backoff.

    See the module docstring for the policy. ``request`` retries the whole call; ``request_stream``
    reads each attempt's stream to completion, retries a transient failure at any point in it, and
    hands over only the complete response, replaying its events.
    """

    def __init__(self, wrapped: Model, policy: ModelRetryPolicy, stats: ModelRetryStats) -> None:
        super().__init__(wrapped)
        self.policy = policy
        self.stats = stats

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        attempts = max(1, self.policy.attempts)
        attempt = 0
        while True:
            attempt += 1
            self.stats.attempts = max(self.stats.attempts, attempt)
            try:
                return await self.wrapped.request(
                    messages, model_settings, model_request_parameters
                )
            except Exception as exc:
                await self._backoff_or_raise(exc, attempt, attempts)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        attempts = max(1, self.policy.attempts)
        attempt = 0
        while True:
            attempt += 1
            self.stats.attempts = max(self.stats.attempts, attempt)
            events: list[ModelResponseStreamEvent] = []
            try:
                last = _clock()  # the request is sent when the wrapped stream is entered
                async with self.wrapped.request_stream(
                    messages, model_settings, model_request_parameters, run_context
                ) as response:
                    async for event in response:
                        now = _clock()
                        wait = now - last
                        if self.stats.max_event_wait is None or wait > self.stats.max_event_wait:
                            self.stats.max_event_wait = wait
                        last = now
                        events.append(event)
                    final = response.get()
                    parameters = response.model_request_parameters
            except Exception as exc:
                # Nothing reached the caller yet (this attempt's stream is closed): retry or raise.
                await self._backoff_or_raise(exc, attempt, attempts)
                continue
            break
        yield CompletedStreamedResponse(
            final, model_request_parameters=parameters, replay_events=events
        )

    async def _backoff_or_raise(self, exc: Exception, attempt: int, attempts: int) -> None:
        """Sleep before the next attempt, or re-raise ``exc`` when it may not be retried.

        Must be called from an ``except`` block for ``exc``: the bare ``raise`` re-raises it with
        its original traceback.
        """
        if not is_transient(exc):
            raise exc
        self.stats.last_error = type(exc).__name__
        if attempt >= attempts:
            raise exc
        base = min(self.policy.backoff_seconds * 2 ** (attempt - 1), _MAX_BACKOFF)
        delay = base * _uniform(0.5, 1.0)
        deadline = self.policy.deadline
        if deadline is not None and time.monotonic() + delay > deadline:
            raise exc
        await _sleep(delay)
