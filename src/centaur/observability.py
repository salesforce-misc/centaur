"""Local Arize Phoenix tracing (parent side).

Observability is opt-in via ``[observability]``. When enabled, a local Phoenix
instance is assumed to already be running (start it yourself, e.g. ``docker run`` the
``arizephoenix/phoenix`` image; centaur does not depend on the Phoenix package); sandboxed
agent turns export their spans to it over OTLP/HTTP, and the child is granted localhost access to
the Phoenix port alongside the model provider.

This module only concerns the *parent*: describing where Phoenix is. The child builds its own
tracer provider from the OTLP endpoint it is handed (see the planner child).
"""

from __future__ import annotations

from dataclasses import dataclass

from centaur.config import Settings


@dataclass
class PhoenixHandle:
    """A running (assumed) local Phoenix the server traces to."""

    endpoint: str
    host: str
    port: int
    project_name: str

    def close(self) -> None:
        # Phoenix is owned externally; nothing to release here.
        pass


def start_observability(settings: Settings) -> PhoenixHandle | None:
    """Return a handle to the (externally run) Phoenix per config, or ``None`` when disabled."""
    obs = settings.observability
    if not obs.enabled:
        return None
    return PhoenixHandle(
        endpoint=settings.phoenix_endpoint,
        host=obs.host,
        port=obs.port,
        project_name=obs.project_name,
    )
