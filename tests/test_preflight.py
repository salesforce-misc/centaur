from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from centaur import preflight
from centaur.config import (
    BuildenvConfig,
    LLMConfig,
    ModelConfig,
    PlanConfig,
    SandboxConfig,
    SandboxProfileConfig,
    ServerSettings,
    Settings,
)


def _settings(
    tmp_path: Path,
    *,
    context_repos: list[str] | None = None,
    model: str = "anthropic:claude-opus-5-5",
    review_model: str = "anthropic:claude-sonnet-5-5",
    sandbox: SandboxConfig | None = None,
    buildenv: BuildenvConfig | None = None,
) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        plan=PlanConfig(planner=ModelConfig(model=model), reviewer=ModelConfig(model=review_model)),
        context_repos=["github.com/acme/brain"] if context_repos is None else context_repos,
        state_dir=str(tmp_path / "state"),
        sandbox=sandbox or SandboxConfig(),
        buildenv=buildenv or BuildenvConfig(),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


_KEY_ENVS = ("LLM_GATEWAY_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")


@pytest.fixture(autouse=True)
def good_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Model keys are env-only: start from a clean env with just the default provider's key set.
    for var in _KEY_ENVS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")


async def _preflight(settings: Settings) -> dict[str, object]:
    """Run preflight against ``settings``."""
    return await preflight.run_preflight(settings=settings)


async def test_all_ready_when_everything_resolves(tmp_path: Path) -> None:
    report = await _preflight(_settings(tmp_path))
    checks = report["checks"]
    assert isinstance(checks, dict)
    assert checks["plan_model"]["status"] == "ready"
    assert checks["review_model"]["status"] == "ready"
    assert checks["model_api_key"]["status"] == "ready"
    assert checks["model_api_key"]["detail"] == "anthropic: from env ANTHROPIC_API_KEY"
    assert "llm_api_key" not in checks
    assert checks["context_repos"]["status"] == "ready"
    # fastmcp-tasks is a declared dependency, so the tasks check is ready in-tree.
    assert checks["tasks"]["status"] == "ready"
    # Observability is off by default, so it is reported as skipped rather than failed.
    assert checks["observability"]["status"] == "skipped"
    # ready reflects the absence of any failed check (git/gh/sandbox may vary by host).
    assert report["ready"] == all(c["status"] != "failed" for c in checks.values())


async def test_host_check_names_the_os_and_toolchains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.sandbox.host import HostProfile

    profile = HostProfile(os_name="debian", providers=("debian", "homebrew", "uv-python"))
    monkeypatch.setattr(preflight, "host_profile", lambda: profile)
    checks = (await _preflight(_settings(tmp_path)))["checks"]
    assert isinstance(checks, dict)
    assert checks["host"] == {
        "status": "ready",
        "detail": "debian (gnu userland); toolchains: homebrew, uv-python",
    }


async def test_host_check_warns_on_an_unrecognized_distro_but_stays_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.sandbox.host import HostProfile

    profile = HostProfile(
        os_name="linux", providers=("linux",), warnings=("unrecognized Linux distribution 'arch'",)
    )
    monkeypatch.setattr(preflight, "host_profile", lambda: profile)
    checks = (await _preflight(_settings(tmp_path)))["checks"]
    assert isinstance(checks, dict)
    assert checks["host"]["status"] == "ready"
    assert checks["host"]["detail"].startswith("WARNING: unrecognized Linux distribution 'arch'")
    assert "toolchains: none" in checks["host"]["detail"]


async def test_missing_config_is_not_ready_and_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No scaffolding: a missing config is a failed check naming the path and the configure command.
    from centaur import config

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    target = config.default_config_path()
    assert not target.exists()
    report = await preflight.run_preflight()
    assert report["ready"] is False
    checks = report["checks"]
    assert isinstance(checks, dict)
    assert checks["config"]["status"] == "failed"
    assert str(target) in checks["config"]["detail"]
    assert "centaur configure" in checks["config"]["detail"]
    assert not target.exists()
    assert not (tmp_path / "xdg").exists() or list((tmp_path / "xdg").rglob("*.toml")) == []


async def test_config_check_reports_loaded_when_file_present(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.path.write_text("schema_version = 1\n")
    checks = await _checks(settings)
    assert checks["config"] == {"status": "ready", "detail": f"loaded {settings.path}"}


async def test_sandbox_policy_reports_tight_defaults(tmp_path: Path) -> None:
    # Both profiles are tight by default (nothing beyond the derived gateways): the report says so.
    report = await _preflight(_settings(tmp_path))
    checks = report["checks"]
    assert isinstance(checks, dict)
    policy = checks["sandbox_policy"]
    assert policy["status"] == "ready"
    assert "plan:" in policy["detail"] and "implement:" in policy["detail"]
    assert "none" in policy["detail"]  # no extra egress / loopback configured


async def test_sandbox_policy_reports_configured_profile(tmp_path: Path) -> None:
    # What a developer opts into is surfaced so the envelope is visible without starting a run.
    sandbox = SandboxConfig(
        implement=SandboxProfileConfig(egress_allow=["pypi.org"], loopback_ports=[5432])
    )
    report = await _preflight(_settings(tmp_path, sandbox=sandbox))
    checks = report["checks"]
    assert isinstance(checks, dict)
    policy = checks["sandbox_policy"]
    assert policy["status"] == "ready"
    assert "pypi.org" in policy["detail"]
    assert "5432" in policy["detail"]


async def test_sandbox_policy_reports_the_proxy_worker_threads(tmp_path: Path) -> None:
    default = (await _preflight(_settings(tmp_path)))["checks"]
    configured = (
        await _preflight(_settings(tmp_path, sandbox=SandboxConfig(proxy_worker_threads=6)))
    )["checks"]
    assert isinstance(default, dict) and isinstance(configured, dict)
    assert "proxy_worker_threads[4]" in default["sandbox_policy"]["detail"]
    assert "proxy_worker_threads[6]" in configured["sandbox_policy"]["detail"]


async def test_sandbox_policy_warns_on_allow_all_egress(tmp_path: Path) -> None:
    sandbox = SandboxConfig(implement=SandboxProfileConfig(allow_all_egress=True))
    report = await _preflight(_settings(tmp_path, sandbox=sandbox))
    checks = report["checks"]
    assert isinstance(checks, dict)
    policy = checks["sandbox_policy"]
    # Allow-all is supported but must never be silent: it is surfaced as a warning (still ready).
    assert policy["status"] == "ready"
    assert "WARNING" in policy["detail"]
    assert "allow_all_egress" in policy["detail"]


async def test_missing_context_repos_is_skipped_not_fatal(tmp_path: Path) -> None:
    # context_repos is optional reference grounding, so an empty value must NOT fail preflight on an
    # otherwise-working setup.
    settings = _settings(tmp_path, context_repos=[])
    report = await _preflight(settings)
    checks = report["checks"]
    assert isinstance(checks, dict)
    assert checks["context_repos"]["status"] == "skipped"
    assert "optional" in checks["context_repos"]["detail"]


async def test_context_repos_set_is_ready_and_lists_the_entries(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path, context_repos=["github.com/acme/brain", "https://x.example/r.git"]
    )
    checks = (await _preflight(settings))["checks"]
    assert isinstance(checks, dict)
    assert checks["context_repos"]["status"] == "ready"
    assert "github.com/acme/brain" in checks["context_repos"]["detail"]
    assert "https://x.example/r.git" in checks["context_repos"]["detail"]


# --- readiness and the agent-model check set ------------------------------------------------------


async def test_readiness_is_all_non_failed_checks(tmp_path: Path) -> None:
    report = await _preflight(_settings(tmp_path))
    checks = report["checks"]
    assert isinstance(checks, dict)
    assert report["ready"] == all(c["status"] != "failed" for c in checks.values())


def test_preflight_checks_exactly_the_agent_models() -> None:
    assert {key for key, _agent in preflight._AGENT_MODEL_CHECKS} == set(_AGENT_MODEL_CHECKS)


# --- every agent model is checked OFFLINE against [llm].backend; keys come from env vars ----------

_AGENT_MODEL_CHECKS = (
    "plan_model",
    "review_model",
    "impl_model",
    "impl_review_model",
    "verify_model",
    "judge_model",
)


def _agent_settings(tmp_path: Path, **tables: Any) -> Settings:
    """Default settings with per-table overrides.

    Bare ``model`` / ``reasoning`` keys in a table dict are folded into that tool's
    ``[tool.defaults]`` ModelConfig (e.g. ``reflect={"model": "x"}`` -> ``[reflect.defaults]``).
    Other keys (sub-agents, orchestration) pass through, so a nested
    ``plan={"planner": ModelConfig(reasoning="high")}`` still works.
    """
    from centaur import config

    classes = {
        "llm": config.LLMConfig,
        "plan": config.PlanConfig,
        "implement": config.ImplementConfig,
        "verify": config.VerifyConfig,
        "reflect": config.ReflectConfig,
    }
    kwargs: dict[str, Any] = {}
    for table, fields in tables.items():
        if table == "llm":
            kwargs[table] = classes[table](**fields)
            continue
        fields = dict(fields)
        defaults_kw = {k: fields.pop(k) for k in ("model", "reasoning") if k in fields}
        if defaults_kw:
            fields["defaults"] = config.ModelConfig(**defaults_kw)
        kwargs[table] = classes[table](**fields)
    server = ServerSettings(
        context_repos=["github.com/acme/brain"], state_dir=str(tmp_path / "state"), **kwargs
    )
    return Settings(path=tmp_path / "config.toml", server=server)


async def _checks(settings: Settings) -> dict[str, dict[str, str]]:
    report = await _preflight(settings)
    checks = report["checks"]
    assert isinstance(checks, dict)
    return checks


async def test_every_agent_model_is_reported_offline_with_provider_and_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Offline: any attempt to build an OpenAI/Anthropic client would be a model network call.
    import anthropic
    import openai

    def no_client(*_a: object, **_k: object) -> None:
        raise AssertionError("preflight must not construct a model client")

    monkeypatch.setattr(openai, "AsyncOpenAI", no_client)
    monkeypatch.setattr(anthropic, "AsyncAnthropic", no_client)
    checks = await _checks(_agent_settings(tmp_path))
    for key in _AGENT_MODEL_CHECKS:
        assert checks[key]["status"] == "ready", (key, checks[key])
    assert checks["plan_model"]["detail"] == "anthropic:claude-opus-5-5 -> anthropic via native"
    assert checks["review_model"]["detail"] == (
        "anthropic:claude-sonnet-5-5 -> anthropic via native"
    )
    assert checks["impl_model"]["detail"] == "anthropic:claude-opus-5-5 -> anthropic via native"


async def test_mixed_native_providers_are_each_reported(tmp_path: Path) -> None:
    settings = _agent_settings(
        tmp_path,
        reflect={"model": "openai:gpt-5.6"},
        verify={"model": "openrouter:anthropic/claude-opus-4.5"},
    )
    checks = await _checks(settings)
    assert checks["judge_model"]["detail"] == "openai:gpt-5.6 -> openai via native"
    assert checks["verify_model"]["detail"] == (
        "openrouter:anthropic/claude-opus-4.5 -> openrouter via native"
    )


async def test_gateway_models_report_the_gateway_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "sk-gw")
    bare = {"model": "claude-opus-5-5"}
    settings = _agent_settings(
        tmp_path,
        llm={"backend": "gateway", "gateway": {"base_url": "https://litellm.example.com/v1"}},
        plan={**bare, "reviewer": ModelConfig(model="claude-sonnet-5-5")},
        implement={**bare, "reviewer": ModelConfig(model="llama3:8b")},
        verify=bare,
        reflect=bare,
    )
    checks = await _checks(settings)
    assert checks["plan_model"]["detail"] == "claude-opus-5-5 -> gateway via gateway"
    assert checks["impl_review_model"]["detail"] == "llama3:8b -> gateway via gateway"
    assert checks["model_api_key"] == {
        "status": "ready",
        "detail": "gateway: from env LLM_GATEWAY_API_KEY",
    }


async def test_bare_id_under_native_fails_the_model_checks(tmp_path: Path) -> None:
    checks = await _checks(_agent_settings(tmp_path, verify={"model": "claude-opus-5-5"}))
    assert checks["verify_model"]["status"] == "failed"
    assert "provider-prefixed" in checks["verify_model"]["detail"]


async def test_credential_check_reports_each_provider_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    settings = _agent_settings(tmp_path, reflect={"model": "openai:gpt-5.6"})
    checks = await _checks(settings)
    cred = checks["model_api_key"]
    assert cred["status"] == "ready"
    assert "from env ANTHROPIC_API_KEY" in cred["detail"]
    assert "from env OPENAI_API_KEY" in cred["detail"]
    # Providers not in use are not checked; the values are never printed.
    assert "OPENROUTER_API_KEY" not in cred["detail"]
    assert "secret" not in cred["detail"]


async def test_credential_check_fails_naming_the_missing_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _agent_settings(tmp_path, reflect={"model": "openrouter:anthropic/claude-opus-4.5"})
    report = await _preflight(settings)
    checks = report["checks"]
    assert isinstance(checks, dict)
    cred = checks["model_api_key"]
    assert cred["status"] == "failed"
    assert "missing env OPENROUTER_API_KEY" in cred["detail"]
    assert "from env ANTHROPIC_API_KEY" in cred["detail"]
    assert "sk-ant-secret" not in cred["detail"]
    assert report["ready"] is False


async def test_credential_check_reports_api_key_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    settings = _agent_settings(
        tmp_path, llm={"anthropic": {"api_key_command": "printf 'tok-cmd-secret'"}}
    )
    cred = (await _checks(settings))["model_api_key"]
    assert cred["status"] == "ready"
    assert cred["detail"] == "anthropic: from api_key_command"
    assert "tok-cmd-secret" not in cred["detail"]


async def test_credential_check_reports_each_provider_source_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # anthropic resolves from its own command, openai from its env var: each reported on its own.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    settings = _agent_settings(
        tmp_path,
        llm={"anthropic": {"api_key_command": "printf 'tok-cmd-secret'"}},
        reflect={"model": "openai:gpt-5.6"},
    )
    cred = (await _checks(settings))["model_api_key"]
    assert cred["status"] == "ready"
    assert "anthropic: from api_key_command" in cred["detail"]
    assert "openai: from env OPENAI_API_KEY" in cred["detail"]
    assert "secret" not in cred["detail"]


async def test_credential_check_fails_naming_the_provider_whose_command_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    settings = _agent_settings(
        tmp_path,
        llm={"openai": {"api_key_command": "exit 7"}},
        reflect={"model": "openai:gpt-5.6"},
    )
    cred = (await _checks(settings))["model_api_key"]
    assert cred["status"] == "failed"
    assert "openai" in cred["detail"]
    assert "exit 7" in cred["detail"]
    # The anthropic key (no command) still resolves from its own env var.
    assert "anthropic: from env ANTHROPIC_API_KEY" in cred["detail"]


# --- llm_backend: [llm].backend + [llm.gateway] validity, as a readable check --------------------


async def test_llm_backend_check_is_ready_for_native_without_base_url(tmp_path: Path) -> None:
    checks = await _checks(_agent_settings(tmp_path))
    assert checks["llm_backend"]["status"] == "ready"
    assert "native" in checks["llm_backend"]["detail"]


async def test_llm_backend_check_names_the_gateway_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "sk-gw")
    settings = _gateway_settings(tmp_path)
    checks = await _checks(settings)
    assert checks["llm_backend"]["status"] == "ready"
    assert "gateway" in checks["llm_backend"]["detail"]
    assert _GW_URL in checks["llm_backend"]["detail"]


@pytest.mark.parametrize(
    ("body", "key"),
    [
        ('[llm]\nbackend = "invalid"\n', "backend"),
        ('[llm]\nbackend = "gateway"\n', "llm.gateway"),
    ],
    ids=["invalid-backend", "gateway-without-table"],
)
async def test_bad_llm_config_file_is_a_failed_config_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, key: str
) -> None:
    cfg = tmp_path / "xdg" / "centaur" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("schema_version = 1\n" + body)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    report = await preflight.run_preflight()
    assert report["ready"] is False
    checks = report["checks"]
    assert isinstance(checks, dict)
    assert checks["config"]["status"] == "failed"
    assert key in checks["config"]["detail"]
    assert "centaur configure" in checks["config"]["detail"]


# --- reasoning sentinel: opt-in, parent-side, baseline then thinking per (model, effort) ---------

_GW_URL = "https://litellm.example.com/v1"


def _gateway_settings(tmp_path: Path, **tables: Any) -> Settings:
    bare = {"model": "claude-opus-5-5"}
    merged: dict[str, Any] = {
        "plan": {**bare, "reviewer": ModelConfig(model="claude-opus-5-5")},
        "implement": {**bare, "reviewer": ModelConfig(model="claude-opus-5-5")},
        "verify": bare,
        "reflect": bare,
    }
    for table, fields in tables.items():
        merged[table] = {**merged.get(table, {}), **fields}
    return _agent_settings(
        tmp_path, llm={"backend": "gateway", "gateway": {"base_url": _GW_URL}}, **merged
    )


class _FakeModel:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id


def _spy(monkeypatch: pytest.MonkeyPatch, *, fail: Any = None) -> dict[str, list[Any]]:
    """Stub preflight's model build + request seam; record every build and probe.

    ``fail(model_id, settings)`` may return an exception to raise for that probe.
    """
    seen: dict[str, list[Any]] = {"builds": [], "probes": []}

    def fake_build(cfg: Any, *, api_key: str, base_url: str | None) -> _FakeModel:
        seen["builds"].append({"cfg": cfg, "api_key": api_key, "base_url": base_url})
        return _FakeModel(cfg.model_id)

    async def fake_probe(model: Any, settings: Any) -> None:
        seen["probes"].append((model.model_id, dict(settings)))
        if fail is not None and (exc := fail(model.model_id, dict(settings))) is not None:
            raise exc

    monkeypatch.setattr(preflight, "build_model", fake_build)
    monkeypatch.setattr(preflight, "_probe_request", fake_probe)
    return seen


def _has_effort(settings: dict[str, Any]) -> bool:
    return settings.get("thinking") not in (None, False) or "openai_reasoning_effort" in settings


def _pairs(probes: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, Any]]:
    """Group probes as consecutive (baseline, thinking) pairs -> [(model_id, effort setting)]."""
    assert len(probes) % 2 == 0, probes
    out: list[tuple[str, Any]] = []
    for (base_id, base), (think_id, think) in zip(probes[::2], probes[1::2], strict=True):
        assert base_id == think_id
        assert not _has_effort(base), base  # baseline carries no effort
        assert "thinking" not in base and "openai_reasoning_effort" not in base
        assert _has_effort(think), think
        out.append((think_id, think.get("thinking", think.get("openai_reasoning_effort"))))
    return out


async def _run(settings: Settings, **kw: Any) -> dict[str, Any]:
    report = await preflight.run_preflight(settings=settings, **kw)
    return report


async def test_reasoning_check_is_skipped_by_default_with_no_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import anthropic
    import openai

    def boom(*_a: object, **_k: object) -> Any:
        raise AssertionError("the default preflight must make no model call or client build")

    async def aboom(*_a: object, **_k: object) -> None:
        raise AssertionError("the default preflight must make no model request")

    monkeypatch.setattr(preflight, "build_model", boom)
    monkeypatch.setattr(preflight, "_probe_request", aboom)
    monkeypatch.setattr(openai, "AsyncOpenAI", boom)
    monkeypatch.setattr(anthropic, "AsyncAnthropic", boom)
    settings = _agent_settings(tmp_path, plan={"reasoning": "high"})
    for report in (
        await preflight.run_preflight(settings=settings),
        await preflight.run_preflight(settings=settings, check_reasoning=False),
    ):
        checks = report["checks"]
        assert isinstance(checks, dict)
        assert checks["reasoning"]["status"] == "skipped"
        assert "check_reasoning" in checks["reasoning"]["detail"]


def test_run_preflight_check_reasoning_defaults_false() -> None:
    import inspect

    param = inspect.signature(preflight.run_preflight).parameters["check_reasoning"]
    assert param.default is False
    assert param.kind is inspect.Parameter.KEYWORD_ONLY


async def test_sentinel_sends_baseline_then_thinking_once_per_distinct_native_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _spy(monkeypatch)
    # (opus, high) is shared by the planner and every implement coder agent; the plan/implement
    # reviewers share (sonnet, high); verify alone is (opus, low). reflect has no effort.
    settings = _agent_settings(
        tmp_path,
        plan={"reasoning": "high"},
        implement={"reasoning": "high"},
        verify={"reasoning": "low"},
    )
    report = await _run(settings, check_reasoning=True)
    pairs = _pairs(seen["probes"])
    assert sorted(pairs) == sorted(
        [
            ("anthropic:claude-opus-5-5", "high"),
            ("anthropic:claude-sonnet-5-5", "high"),
            ("anthropic:claude-opus-5-5", "low"),
        ]
    )
    reasoning = report["checks"]["reasoning"]
    assert reasoning["status"] == "ready", reasoning
    assert "anthropic:claude-opus-5-5" in reasoning["detail"]


async def test_sentinel_on_gateway_sends_openai_reasoning_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "sk-gw-secret")
    seen = _spy(monkeypatch)
    settings = _gateway_settings(tmp_path, plan={"reasoning": "max"})
    report = await _run(settings, check_reasoning=True)
    probes = seen["probes"]
    assert len(probes) == 2
    thinking = probes[1][1]
    assert thinking.get("openai_reasoning_effort") == "xhigh"
    assert "thinking" not in thinking
    assert _pairs(probes) == [("claude-opus-5-5", "xhigh")]
    assert report["checks"]["reasoning"]["status"] == "ready"


async def test_sentinel_skips_unset_and_none_efforts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _spy(monkeypatch)
    settings = _agent_settings(tmp_path, plan={"reasoning": "none"}, verify={"reasoning": "high"})
    report = await _run(settings, check_reasoning=True)
    assert _pairs(seen["probes"]) == [("anthropic:claude-opus-5-5", "high")]
    assert report["checks"]["reasoning"]["status"] == "ready"


@pytest.mark.parametrize("llm", [{}, {"default_reasoning": "none"}], ids=["unset", "none"])
async def test_sentinel_is_skipped_when_no_agent_sets_an_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, llm: dict[str, Any]
) -> None:
    seen = _spy(monkeypatch)
    settings = _agent_settings(tmp_path, llm=llm, plan={"reasoning": "none"})
    report = await _run(settings, check_reasoning=True)
    assert seen["probes"] == []
    assert seen["builds"] == []
    assert report["checks"]["reasoning"]["status"] == "skipped"


def _reject_thinking(status: int) -> Any:
    from pydantic_ai.exceptions import ModelHTTPError

    def fail(model_id: str, settings: dict[str, Any]) -> Exception | None:
        if _has_effort(settings):
            return ModelHTTPError(status_code=status, model_name=model_id, body={"error": "bad"})
        return None

    return fail


async def test_sentinel_fails_loudly_when_the_thinking_request_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy(monkeypatch, fail=_reject_thinking(400))
    settings = _agent_settings(tmp_path, verify={"reasoning": "xhigh"})
    report = await _run(settings, check_reasoning=True)
    reasoning = report["checks"]["reasoning"]
    assert reasoning["status"] == "failed"
    assert "does not accept reasoning effort" in reasoning["detail"]
    assert "anthropic:claude-opus-5-5" in reasoning["detail"]
    assert "xhigh" in reasoning["detail"]
    assert "baseline" not in reasoning["detail"]
    assert report["ready"] is False


async def test_sentinel_reports_a_baseline_failure_not_a_reasoning_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic_ai.exceptions import ModelHTTPError

    def fail(model_id: str, settings: dict[str, Any]) -> Exception | None:
        if not _has_effort(settings):
            return ModelHTTPError(status_code=401, model_name=model_id, body={"error": "auth"})
        return None

    seen = _spy(monkeypatch, fail=fail)
    settings = _agent_settings(tmp_path, verify={"reasoning": "high"})
    report = await _run(settings, check_reasoning=True)
    reasoning = report["checks"]["reasoning"]
    assert reasoning["status"] == "failed"
    assert "baseline" in reasoning["detail"]
    assert "does not accept reasoning effort" not in reasoning["detail"]
    assert "anthropic:claude-opus-5-5" in reasoning["detail"]
    # The thinking request is pointless once the baseline fails.
    assert all(not _has_effort(s) for _m, s in seen["probes"])
    assert report["ready"] is False


async def test_sentinel_builds_through_build_model_with_the_parent_resolved_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _spy(monkeypatch, fail=_reject_thinking(400))
    settings = _agent_settings(tmp_path, verify={"reasoning": "high"})
    report = await _run(settings, check_reasoning=True)
    assert seen["builds"], "the sentinel must build its model via agents.model.build_model"
    for build in seen["builds"]:
        assert build["api_key"] == "sk-ant-secret"
        assert build["base_url"] is None
        assert build["cfg"].backend == "native"
    assert "sk-ant-secret" not in report["checks"]["reasoning"]["detail"]


async def test_sentinel_on_gateway_uses_the_gateway_key_and_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "sk-gw-secret")
    seen = _spy(monkeypatch, fail=_reject_thinking(400))
    report = await _run(
        _gateway_settings(tmp_path, plan={"reasoning": "high"}), check_reasoning=True
    )
    assert seen["builds"]
    for build in seen["builds"]:
        assert build["api_key"] == "sk-gw-secret"
        assert build["base_url"] == _GW_URL
        assert build["cfg"].backend == "gateway"
    detail = report["checks"]["reasoning"]["detail"]
    assert "sk-gw-secret" not in detail
    assert "does not accept reasoning effort" in detail


async def test_sentinel_real_build_path_is_the_agents_model_build() -> None:
    from centaur.agents import model as agent_model

    assert preflight.build_model is agent_model.build_model


@pytest.mark.parametrize(
    ("backend", "model_id"),
    [("native", "anthropic:claude-opus-5-5"), ("gateway", "claude-opus-5-5")],
)
async def test_sentinel_max_tokens_exceeds_the_anthropic_thinking_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, model_id: str
) -> None:
    from pydantic_ai.profiles.anthropic import (
        ANTHROPIC_THINKING_BUDGET_MAP,
        anthropic_model_profile,
    )

    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "sk-gw")
    seen = _spy(monkeypatch)
    if backend == "gateway":
        settings = _gateway_settings(tmp_path, verify={"reasoning": "max"})
    else:
        settings = _agent_settings(tmp_path, verify={"reasoning": "max"})
    await _run(settings, check_reasoning=True)
    probes = seen["probes"]
    assert len(probes) == 2
    profile = anthropic_model_profile("claude-opus-5-5")
    assert profile is not None
    cap = profile.get("anthropic_max_output_tokens")
    for _model, req in probes:
        assert req.get("max_tokens") == cap
        assert req["max_tokens"] > ANTHROPIC_THINKING_BUDGET_MAP["max"]
        assert req.get("timeout"), req
    assert _pairs(probes)[0][0] == model_id


# --- identities -----------------------------------------------------------------------------------


def _identity_settings(tmp_path: Path, profiles: dict[str, dict[str, str]]) -> Settings:
    from centaur.config import IdentityProfile

    settings = _settings(tmp_path)
    settings.server.identities = {k: IdentityProfile(**v) for k, v in profiles.items()}
    return settings


async def _identities_check(settings: Settings) -> dict[str, str]:
    checks = (await _preflight(settings))["checks"]
    assert isinstance(checks, dict)
    result = checks["identities"]
    assert isinstance(result, dict)
    return result


async def test_identities_check_is_skipped_without_profiles(tmp_path: Path) -> None:
    result = await _identities_check(_settings(tmp_path))
    assert result["status"] == "skipped"


async def test_identities_check_lists_profiles_and_fields_without_the_token(
    tmp_path: Path,
) -> None:
    key_file = tmp_path / "id_ed25519_public"
    key_file.write_text("not a real key\n")
    settings = _identity_settings(
        tmp_path,
        {
            "github.com/salesforce-misc": {
                "gh_token_command": "printf 'tok-SECRET-123\\n'",
                "ssh_key": str(key_file),
                "user_email": "someone@example.com",
            },
            "github.com": {"user_name": "Some One"},
        },
    )
    result = await _identities_check(settings)
    assert result["status"] == "ready"
    detail = result["detail"]
    assert "github.com/salesforce-misc" in detail and "github.com:" in detail
    for field in ("gh_token_command", "ssh_key", "user_email", "user_name"):
        assert field in detail
    assert "token ok" in detail
    assert "ssh_key exists" in detail
    assert "tok-SECRET-123" not in detail
    assert str(key_file) not in detail


async def test_identities_check_fails_on_a_failing_token_command_naming_the_profile(
    tmp_path: Path,
) -> None:
    settings = _identity_settings(
        tmp_path,
        {"github.com/acme": {"gh_token_command": "echo LEAKED-OUT; echo LEAKED-ERR >&2; exit 4"}},
    )
    result = await _identities_check(settings)
    assert result["status"] == "failed"
    assert "github.com/acme" in result["detail"]
    assert "LEAKED" not in result["detail"]


async def test_identities_check_fails_when_the_ssh_key_is_missing(tmp_path: Path) -> None:
    missing = tmp_path / "no-such-key"
    settings = _identity_settings(tmp_path, {"github.com/acme": {"ssh_key": str(missing)}})
    result = await _identities_check(settings)
    assert result["status"] == "failed"
    assert "ssh_key missing" in result["detail"]
    assert str(missing) not in result["detail"]


# --- build_credentials ----------------------------------------------------------------------------

_NPM_TOKEN = "npm-PREFLIGHT-SECRET"
_PIP_PASSWORD = "pip-PREFLIGHT-SECRET"


@pytest.fixture
def build_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for var in ("NPM_CONFIG_USERCONFIG", "PIP_CONFIG_FILE", "M2_HOME", "MAVEN_HOME"):
        monkeypatch.delenv(var, raising=False)
    return home


async def _build_credentials_check(settings: Settings) -> dict[str, str]:
    checks = (await _preflight(settings))["checks"]
    assert isinstance(checks, dict)
    result = checks["build_credentials"]
    assert isinstance(result, dict)
    return result


async def test_build_credentials_check_is_skipped_without_host_configs(
    tmp_path: Path, build_home: Path
) -> None:
    result = await _build_credentials_check(_settings(tmp_path))
    assert result["status"] == "skipped"


async def test_preflight_lists_one_shared_maven_route_and_the_go_proxy(
    tmp_path: Path, build_home: Path
) -> None:
    (build_home / ".m2").mkdir()
    (build_home / ".m2" / "settings.xml").write_text(
        "<settings><servers><server><id>central</id><username>u</username>"
        "<password>maven-SECRET</password></server></servers>"
        "<profiles><profile><repositories><repository><id>central</id>"
        "<url>https://reg.example/java/</url></repository></repositories>"
        "<pluginRepositories><pluginRepository><id>central</id>"
        "<url>https://reg.example/java</url></pluginRepository></pluginRepositories>"
        "</profile></profiles></settings>"
    )
    settings = _settings(
        tmp_path,
        buildenv=BuildenvConfig(go_proxy="https://u:go-SECRET@reg.example/go/"),
        sandbox=SandboxConfig(implement=SandboxProfileConfig(egress_allow=["reg.example"])),
    )
    result = await _build_credentials_check(settings)
    assert result["status"] == "ready"
    assert result["detail"].count("reg.example/java") == 1
    assert "reg.example/go" in result["detail"]
    assert "SECRET" not in repr(result)


async def test_preflight_rejects_conflicting_credentials_only_on_allowed_routes(
    tmp_path: Path, build_home: Path
) -> None:
    buildenv = BuildenvConfig(
        pypi_index="https://u:pip-SECRET@reg.example/shared/simple/",
        go_proxy="https://u:go-SECRET@reg.example/shared/",
    )
    blocked = await _build_credentials_check(_settings(tmp_path, buildenv=buildenv))
    assert blocked["status"] == "ready"
    sandbox = SandboxConfig(implement=SandboxProfileConfig(egress_allow=["reg.example"]))
    allowed = await _build_credentials_check(
        _settings(tmp_path, buildenv=buildenv, sandbox=sandbox)
    )
    assert allowed["status"] == "failed"
    assert "reg.example/shared" in allowed["detail"]
    assert "SECRET" not in repr((blocked, allowed))


async def test_preflight_reports_unsupported_registry_without_credentials(
    tmp_path: Path, build_home: Path, caplog: pytest.LogCaptureFixture
) -> None:
    registry = f"https://reg.example/npm/?token={_NPM_TOKEN}"
    settings = _settings(tmp_path, buildenv=BuildenvConfig(npm_registry=registry))
    report = await _preflight(settings)
    assert report["ready"] is False
    checks = report["checks"]
    assert isinstance(checks, dict)
    assert checks["build_credentials"]["status"] == "failed"
    assert _NPM_TOKEN not in repr(report) + caplog.text


async def test_build_credentials_check_lists_routes_and_dropped_hosts_without_values(
    tmp_path: Path, build_home: Path
) -> None:
    (build_home / ".npmrc").write_text(
        f"//reg.example/npm/group/:_authToken={_NPM_TOKEN}\n"
        "//blocked.example/npm/:_authToken=blocked-PREFLIGHT-SECRET\n"
    )
    (build_home / ".config" / "pip").mkdir(parents=True)
    (build_home / ".config" / "pip" / "pip.conf").write_text(
        f"[global]\nindex-url = https://u:{_PIP_PASSWORD}@nx.example/repository/pypi-all/simple\n"
    )
    sandbox = SandboxConfig(
        implement=SandboxProfileConfig(egress_allow=["reg.example", "nx.example"])
    )
    result = await _build_credentials_check(_settings(tmp_path, sandbox=sandbox))
    assert result["status"] == "ready"
    detail = result["detail"]
    for fact in ("npm", "reg.example", "/npm/group", "bearer"):
        assert fact in detail
    for fact in ("pip", "nx.example", "/repository/pypi-all", "basic"):
        assert fact in detail
    # A host outside the implement allow-list is reported as dropped, still without its value.
    assert "blocked.example" in detail
    # The ecosystem gating markers are named.
    for marker in ("package.json", "pyproject.toml", "pom.xml"):
        assert marker in detail
    for secret in (_NPM_TOKEN, _PIP_PASSWORD, "blocked-PREFLIGHT-SECRET"):
        assert secret not in detail
    report = await _preflight(_settings(tmp_path, sandbox=sandbox))
    assert _NPM_TOKEN not in repr(report)
    assert _PIP_PASSWORD not in repr(report)
