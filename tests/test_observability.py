from __future__ import annotations

from pathlib import Path
from typing import Any

from centaur.agents.tracing import agent_tracing
from centaur.config import LLMConfig, ObservabilityConfig, ServerSettings, Settings
from centaur.observability import PhoenixHandle, start_observability


def _settings(obs: ObservabilityConfig) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        context_repos=["github.com/acme/brain"],
        observability=obs,
    )
    return Settings(path=Path("/tmp/c.toml"), server=server)


def test_disabled_observability_returns_no_handle() -> None:
    assert start_observability(_settings(ObservabilityConfig())) is None


def test_enabled_observability_describes_the_endpoint() -> None:
    settings = _settings(ObservabilityConfig(enabled=True, port=6006, project_name="centaur"))
    handle = start_observability(settings)
    assert isinstance(handle, PhoenixHandle)
    assert handle.endpoint == "http://127.0.0.1:6006/v1/traces"
    assert handle.project_name == "centaur"
    assert settings.phoenix_endpoint == handle.endpoint


def test_agent_tracing_is_a_noop_without_an_endpoint() -> None:
    with agent_tracing(endpoint=None, project_name="p", run_name="r") as tracing:
        assert tracing.instrument is None
        assert tracing.trace_id is None


def test_bridge_graph_spans_tags_logfire_with_the_project(monkeypatch: Any) -> None:
    # Regression: logfire.configure installs a global provider that agent spans now emit through; it
    # must carry the project resource or spans land in Phoenix's "default" project.
    import logfire

    captured: dict[str, Any] = {}

    def fake_configure(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(logfire, "configure", fake_configure)
    from centaur.agents.tracing import _bridge_graph_spans

    _bridge_graph_spans("http://127.0.0.1:6006/v1/traces", "centaur")
    assert captured["resource_attributes"] == {"openinference.project.name": "centaur"}
    assert captured["send_to_logfire"] is False
