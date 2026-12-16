"""Child-side OpenTelemetry tracing for sandboxed agent turns.

Inside the sandbox the child exports spans over OTLP/HTTP to the local Phoenix the parent runs,
reachable on the one allow-listed localhost port. This builds the tracer provider from an endpoint,
returns pydantic-ai ``InstrumentationSettings`` for the agent, and bridges pydantic-graph's logfire
spans onto the same provider so graph-node transitions appear in the same trace tree.

All of this is a no-op when no endpoint is configured, so an un-instrumented turn pays nothing.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


@dataclass
class TurnTracing:
    """What a turn needs from tracing: the agent instrument and this turn's trace id.

    Both are ``None`` when tracing is disabled (no endpoint). ``trace_id`` is the 32-char hex OTEL
    trace id of the root turn span, captured once the span is live and readable after the ``with``
    block exits (the handle is yielded by reference), so the child can persist it for the parent to
    surface for observability later.
    """

    instrument: Any | None = None
    trace_id: str | None = None


@contextmanager
def agent_tracing(
    *, endpoint: str | None, project_name: str, run_name: str
) -> Iterator[TurnTracing]:
    """Yield a :class:`TurnTracing` for the agent turn (a no-op handle when tracing is disabled).

    Wrap the whole turn in this: it opens one root span so the agent and graph spans share a parent,
    and on exit flushes the provider so a short-lived child does not drop spans before it ends.
    """
    if not endpoint:
        yield TurnTracing()
        return

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from pydantic_ai.models.instrumented import InstrumentationSettings

    resource = Resource.create({"openinference.project.name": project_name})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    _bridge_graph_spans(endpoint, project_name)

    settings = InstrumentationSettings(tracer_provider=provider)
    tracer = provider.get_tracer("centaur")
    # Tag the root turn span as a CHAIN so Phoenix categorises it (it wraps the AGENT, LLM, and TOOL
    # spans) rather than showing it as an "unknown" kind.
    attributes = {"openinference.span.kind": "CHAIN"}
    handle = TurnTracing(instrument=settings)
    try:
        with tracer.start_as_current_span(run_name, attributes=attributes) as span:
            # 128-bit OTEL id as 32-char hex: the exact form Phoenix stores and queries by.
            handle.trace_id = format(span.get_span_context().trace_id, "032x")
            yield handle
    finally:
        provider.force_flush()
        provider.shutdown()


def _bridge_graph_spans(endpoint: str, project_name: str) -> None:
    """Route pydantic-graph's logfire spans to the same OTLP endpoint so graph nodes trace too.

    ``logfire.configure`` installs a global tracer provider that newer pydantic-ai versions emit the
    agent spans through. That global provider does not inherit our resourced provider's project tag,
    so without ``resource_attributes`` the spans land in Phoenix's ``default`` project instead of
    ``project_name``. Set the project here too so both emission paths agree.
    """
    try:
        import logfire
    except ImportError:  # pragma: no cover - logfire ships with pydantic-ai
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    logfire.configure(
        send_to_logfire=False,
        console=False,
        resource_attributes={"openinference.project.name": project_name},
        additional_span_processors=[SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint))],
    )
