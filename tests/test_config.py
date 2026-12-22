from __future__ import annotations

from pathlib import Path

import pytest

from centaur import config
from centaur.config import ConfigError, SecretNotFoundError, load_settings

DOCUMENT = """\
schema_version = 1

context_repos = ["github.com/acme/handbook", "github.com/acme/shared"]

[llm]
backend = "native"
"""

_MODEL_KEY_ENVS = (
    "LLM_GATEWAY_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    target = tmp_path / "config.toml"
    target.write_text(DOCUMENT)
    return target


@pytest.fixture(autouse=True)
def no_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Model keys and the gateway URL come from the environment; start every test without them.
    for var in _MODEL_KEY_ENVS:
        monkeypatch.delenv(var, raising=False)


def test_flat_document_loads_all_tables(path: Path) -> None:
    settings = load_settings(path)
    assert settings.llm.backend == "native"
    assert settings.llm.gateway is None
    assert settings.context_repos == ["github.com/acme/handbook", "github.com/acme/shared"]


def test_plan_timeout_defaults_to_forty_minutes(path: Path) -> None:
    # The planner inherits the tool's populated [plan.defaults].timeout_seconds (built-in 2400s).
    settings = load_settings(path)
    assert settings.resolved_model_config("plan.planner").timeout_seconds == 2400.0
    assert settings.resolved_model_config("plan.reviewer").timeout_seconds == 2400.0
    assert config._plan_defaults_baseline().timeout_seconds == 2400.0


def test_plan_timeout_can_be_overridden(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[plan.defaults]\ntimeout_seconds = 900\n[llm]\n")
    assert load_settings(override).resolved_model_config("plan.planner").timeout_seconds == 900.0


def test_plan_request_limit_default_and_override(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    assert load_settings(override).resolved_model_config("plan.planner").request_limit == 60
    override.write_text("[plan.defaults]\nrequest_limit = 300\n[llm]\n")
    assert load_settings(override).resolved_model_config("plan.planner").request_limit == 300


def test_plan_tool_retries_default_and_override(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    assert load_settings(override).resolved_model_config("plan.planner").tool_retries == 4
    override.write_text("[plan.defaults]\ntool_retries = 8\n[llm]\n")
    assert load_settings(override).resolved_model_config("plan.planner").tool_retries == 8


def test_implement_defaults_and_override(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    settings = load_settings(override)
    impl = settings.implement
    # Orchestration fields stay on the tool table.
    assert impl.max_review_loops == 3
    # Model + budgets resolve through [implement.defaults]; the discoverer inherits them.
    rc = settings.resolved_model_config("implement.discoverer")
    assert (
        rc.model == "anthropic:claude-opus-5-5"
    )  # unset model_id resolves to the built-in default
    # Default RLIMIT_FSIZE is generous (1 GiB) so `uv sync` can download large wheels.
    assert rc.max_file_mib == 1024
    # The retired `egress` key is ignored (the table ignores unknown keys), so an old config loads.
    override.write_text('[implement]\nmax_review_loops = 1\negress = "allowlist"\n[llm]\n')
    impl = load_settings(override).implement
    assert impl.max_review_loops == 1


def test_implement_soft_limit_moves_with_the_hard_limit(tmp_path: Path) -> None:
    # Setting ONLY request_limit moves the derived soft limit with it (no stale absolute soft).
    override = tmp_path / "c.toml"
    override.write_text("[implement.defaults]\nrequest_limit = 2000\n[llm]\n")
    rc = load_settings(override).resolved_model_config("implement.implementer")
    assert rc.request_limit == 2000
    assert rc.request_soft_fraction == 0.8
    assert rc.request_soft_limit == 1600
    assert rc.warning_start < 1600


def test_plan_soft_limit_moves_with_a_per_agent_hard_limit(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[plan.planner]\nrequest_limit = 30\n[llm]\n")
    settings = load_settings(override)
    rc = settings.resolved_model_config("plan.planner")
    assert (rc.request_limit, rc.request_soft_limit) == (30, 24)
    # The reviewer keeps the tool fallback.
    rv = settings.resolved_model_config("plan.reviewer")
    assert (rv.request_limit, rv.request_soft_limit) == (60, 48)


def test_plan_request_soft_fraction_default_and_override(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    rc = load_settings(override).resolved_model_config("plan.planner")
    assert (rc.request_limit, rc.request_soft_fraction, rc.request_soft_limit) == (60, 0.8, 48)
    override.write_text("[plan.defaults]\nrequest_soft_fraction = 0.5\n[llm]\n")
    rc = load_settings(override).resolved_model_config("plan.planner")
    assert (rc.request_soft_fraction, rc.request_soft_limit) == (0.5, 30)


def test_review_loop_config_defaults_and_override(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    settings = load_settings(override)
    plan = settings.plan
    # The reviewer override is EMPTY (inherits); its cheaper-model default (Sonnet) is a built-in
    # fallback applied in agent_model, not a field on the sub-table. It inherits every budget from
    # [plan.defaults].
    assert plan.reviewer.model is None
    assert settings.agent_model("plan.reviewer") == "anthropic:claude-sonnet-5-5"
    assert plan.max_review_iterations == 3
    rc = settings.resolved_model_config("plan.reviewer")
    assert rc.request_limit == 60
    assert rc.request_soft_limit == 48
    override.write_text(
        '[plan.reviewer]\nmodel = "anthropic:claude-sonnet-5"\n'
        "[plan]\nmax_review_iterations = 1\n"
        "[llm]\n"
    )
    settings = load_settings(override)
    assert settings.agent_model("plan.reviewer") == "anthropic:claude-sonnet-5"
    assert settings.plan.max_review_iterations == 1


def test_review_soft_fraction_override_applies_to_its_own_hard_limit(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[plan.reviewer]\nrequest_limit = 50\nrequest_soft_fraction = 0.9\n[llm]\n")
    rc = load_settings(override).resolved_model_config("plan.reviewer")
    assert rc.request_limit == 50
    assert rc.request_soft_limit == 45


def test_explicit_tool_model_moves_the_reviewer_too(tmp_path: Path) -> None:
    # With [plan.defaults].model set and no reviewer override, the reviewer follows the configured
    # tool model -- the built-in Sonnet fallback applies only while the tool model is the built-in.
    override = tmp_path / "c.toml"
    override.write_text('[plan.defaults]\nmodel = "anthropic:opus-custom"\n[llm]\n')
    settings = load_settings(override)
    assert settings.agent_model("plan.planner") == "anthropic:opus-custom"
    assert settings.agent_model("plan.reviewer") == "anthropic:opus-custom"


def test_reviewer_reasoning_only_does_not_flip_the_model(tmp_path: Path) -> None:
    # Setting ONLY [plan.reviewer].reasoning leaves the model resolving to the built-in Sonnet
    # fallback (the reviewer override has no model), not silently to the tool's opus default.
    override = tmp_path / "c.toml"
    override.write_text('[plan.reviewer]\nreasoning = "medium"\n[llm]\n')
    settings = load_settings(override)
    assert settings.agent_model("plan.reviewer") == "anthropic:claude-sonnet-5-5"
    assert settings.effective_reasoning("plan.reviewer") == "medium"


def test_explicit_implement_tool_model_moves_the_reviewer_too(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text('[implement.defaults]\nmodel = "anthropic:opus-custom"\n[llm]\n')
    settings = load_settings(override)
    assert settings.agent_model("implement.implementer") == "anthropic:opus-custom"
    assert settings.agent_model("implement.reviewer") == "anthropic:opus-custom"


def test_loop_detection_defaults_and_override(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    rc = load_settings(override).resolved_model_config("plan.planner")
    assert rc.loop_window == 10
    assert rc.loop_repeated_call_threshold == 5
    assert rc.loop_repeated_result_threshold == 3
    override.write_text(
        "[plan.defaults]\n"
        "loop_window = 6\nloop_repeated_call_threshold = 2\nloop_repeated_result_threshold = 4\n"
        "[llm]\n"
    )
    rc = load_settings(override).resolved_model_config("plan.planner")
    assert rc.loop_window == 6
    assert rc.loop_repeated_call_threshold == 2
    assert rc.loop_repeated_result_threshold == 4


# --- one budget mechanism: request_soft_fraction + budget_points ----------------------------------

_AGENT_FALLBACK_BUDGETS: dict[str, tuple[int, int]] = {
    "plan.planner": (60, 48),
    "plan.reviewer": (60, 48),
    "implement.discoverer": (200, 160),
    "implement.test_author": (200, 160),
    "implement.implementer": (200, 160),
    "implement.reviewer": (200, 160),
    "verify.verifier": (200, 160),
    "reflect.judge": (10, 8),
}


def test_fallback_budget_table_covers_every_agent() -> None:
    from typing import get_args

    assert set(_AGENT_FALLBACK_BUDGETS) == set(get_args(config.AgentName))


@pytest.mark.parametrize(("agent", "budget"), sorted(_AGENT_FALLBACK_BUDGETS.items()))
def test_every_agent_resolves_every_field_but_reasoning_to_a_concrete_value(
    tmp_path: Path, agent: str, budget: tuple[int, int]
) -> None:
    import dataclasses

    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    rc = load_settings(override).resolved_model_config(agent)  # type: ignore[arg-type]
    for f in dataclasses.fields(rc):
        if f.name == "reasoning":
            continue
        assert getattr(rc, f.name) is not None, (agent, f.name)
    # Every ModelConfig field is a ResolvedModelConfig field (none silently dropped).
    assert set(config.ModelConfig.model_fields) <= {f.name for f in dataclasses.fields(rc)}
    assert (rc.request_limit, rc.request_soft_limit) == budget
    assert rc.request_soft_fraction == 0.8
    assert 1 <= rc.warning_start < rc.request_soft_limit < rc.request_limit


def test_every_tool_baseline_populates_every_field_but_reasoning() -> None:
    for baseline in (
        config._plan_defaults_baseline(),
        config._coder_defaults_baseline(),
        config._judge_defaults_baseline(),
    ):
        for name in config.ModelConfig.model_fields:
            if name == "reasoning":
                continue
            assert getattr(baseline, name) is not None, name
        assert baseline.request_soft_fraction == 0.8


def test_judge_fallback_carries_the_coder_retries_loops_and_file_cap(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    rc = load_settings(override).resolved_model_config("reflect.judge")
    assert rc.tool_retries == 4
    assert (rc.loop_window, rc.loop_repeated_call_threshold, rc.loop_repeated_result_threshold) == (
        10,
        5,
        3,
    )
    assert rc.max_file_mib == 1024
    assert rc.timeout_seconds == 300.0
    planner = load_settings(override).resolved_model_config("plan.planner")
    assert planner.max_file_mib == 1024


def test_budget_points_small_budget_keeps_one_request_each_side() -> None:
    assert config.budget_points(2, 0.8) == (1, 1)
    assert config.budget_points(2, 0.01) == (1, 1)
    assert config.budget_points(2, 0.99) == (1, 1)


def test_budget_points_judge_budget_warns_before_the_soft_limit() -> None:
    soft, warn = config.budget_points(10, 0.8)
    assert soft == 8
    assert 1 <= warn < 8


def test_budget_points_large_budget() -> None:
    soft, warn = config.budget_points(2000, 0.8)
    assert soft == 1600
    assert 1 <= warn < 1600


@pytest.mark.parametrize("hard", [2, 3, 4, 5, 7, 10, 11, 25, 60, 99, 200, 1999, 2000])
@pytest.mark.parametrize("fraction", [0.01, 0.1, 0.33, 0.5, 0.8, 0.9, 0.99])
def test_budget_points_invariants(hard: int, fraction: float) -> None:
    import math

    soft, warn = config.budget_points(hard, fraction)
    assert soft == min(hard - 1, max(1, math.floor(hard * fraction)))
    assert 1 <= warn <= soft <= hard - 1


def test_resolved_soft_limit_and_warning_start_come_from_budget_points(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text(
        "[verify.verifier]\nrequest_limit = 37\nrequest_soft_fraction = 0.6\n[llm]\n"
    )
    rc = load_settings(override).resolved_model_config("verify.verifier")
    assert (rc.request_soft_limit, rc.warning_start) == config.budget_points(37, 0.6)


@pytest.mark.parametrize(
    ("table", "agent"),
    [
        ("plan.planner", "plan.planner"),
        ("implement.defaults", "implement.implementer"),
        ("verify.verifier", "verify.verifier"),
    ],
)
def test_a_leftover_request_soft_limit_key_is_ignored(
    tmp_path: Path, table: str, agent: str
) -> None:
    # An unknown key is ignored like any other: the budget is exactly what it is without it.
    baseline = tmp_path / "base.toml"
    baseline.write_text("[llm]\n")
    target = tmp_path / "c.toml"
    target.write_text(f"[llm]\n[{table}]\nrequest_soft_limit = 40\n")
    want = load_settings(baseline).resolved_model_config(agent)
    rc = load_settings(target).resolved_model_config(agent)
    assert rc.request_soft_fraction == 0.8
    assert rc == want


@pytest.mark.parametrize("fraction", [0, 1, 1.5, -0.1])
def test_request_soft_fraction_must_be_strictly_between_zero_and_one(
    tmp_path: Path, fraction: float
) -> None:
    target = tmp_path / "c.toml"
    target.write_text(f"[llm]\n[implement.defaults]\nrequest_soft_fraction = {fraction}\n")
    with pytest.raises((ConfigError, ValueError)):
        load_settings(target)


def test_request_soft_fraction_half_is_accepted(tmp_path: Path) -> None:
    target = tmp_path / "c.toml"
    target.write_text("[llm]\n[implement.defaults]\nrequest_soft_fraction = 0.5\n")
    rc = load_settings(target).resolved_model_config("implement.implementer")
    assert (rc.request_soft_fraction, rc.request_soft_limit) == (0.5, 100)


@pytest.mark.parametrize(
    "body",
    [
        "request_limit = 1",
        "loop_repeated_call_threshold = 0",
        "loop_repeated_result_threshold = 0",
        "model_attempts = 0",
    ],
)
def test_zero_or_uncapped_limits_are_rejected(tmp_path: Path, body: str) -> None:
    target = tmp_path / "c.toml"
    target.write_text(f"[llm]\n[verify.verifier]\n{body}\n")
    with pytest.raises((ConfigError, ValueError)):
        load_settings(target)


def test_minimum_limits_are_accepted(tmp_path: Path) -> None:
    target = tmp_path / "c.toml"
    target.write_text("[llm]\n[verify.verifier]\nrequest_limit = 2\nmodel_attempts = 1\n")
    rc = load_settings(target).resolved_model_config("verify.verifier")
    assert (rc.request_limit, rc.request_soft_limit, rc.warning_start) == (2, 1, 1)
    assert rc.model_attempts == 1


# Example artifact hosts an operator would declare in [sandbox.implement].egress_allow (centaur no
# longer builds any in). Used by the sandbox-policy tests below.
ARTIFACT_HOSTS = ("pypi.org", "files.pythonhosted.org")


def test_sandbox_policy_defaults_are_tight_for_both_profiles(tmp_path: Path) -> None:
    # Tight by default: NO artifact host is built in for either profile (an operator declares the
    # ones a build needs in [sandbox.implement].egress_allow). Beyond the derived model-backend
    # hosts (added by the runner, not here) egress is empty. No loopback, no open egress.
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    sandbox = load_settings(override).sandbox
    assert sandbox.resolve("plan").egress_allow == ()
    assert sandbox.resolve("implement").egress_allow == ()
    for profile in ("plan", "implement"):
        resolved = sandbox.resolve(profile)
        assert resolved.loopback_ports == ()
        assert resolved.allow_all_egress is False


def test_settings_deps_dir_lives_under_state_dir(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text(f'state_dir = "{tmp_path / "custom"}"\n[llm]\n')
    settings = load_settings(override)
    assert settings.deps_dir == settings.state_dir / "__deps__"
    assert settings.deps_dir == tmp_path / "custom" / "__deps__"


def test_implement_profile_egress_is_exactly_what_the_operator_declares(tmp_path: Path) -> None:
    # No built-in artifact host: the implement profile's egress is exactly the operator's entries.
    override = tmp_path / "c.toml"
    override.write_text(
        '[llm]\n[sandbox.implement]\negress_allow = ["pypi.org", "files.pythonhosted.org"]\n'
    )
    sandbox = load_settings(override).sandbox
    impl = sandbox.resolve("implement").egress_allow
    assert set(impl) == {"pypi.org", "files.pythonhosted.org"}
    assert len(impl) == len(set(impl))  # deduplicated
    assert sandbox.resolve("plan").egress_allow == ()


def test_shared_egress_allow_applies_to_both_profiles(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text('[llm]\n[sandbox]\negress_allow = ["pypi.org"]\n')
    sandbox = load_settings(override).sandbox
    assert sandbox.resolve("implement").egress_allow == ("pypi.org",)
    assert sandbox.resolve("plan").egress_allow == ("pypi.org",)


def test_describe_names_the_dependency_cache_and_java_home(tmp_path: Path) -> None:
    from centaur.config import ResolvedSandboxPolicy

    policy = ResolvedSandboxPolicy(egress_allow=ARTIFACT_HOSTS, loopback_ports=(0,))
    deps = tmp_path / "state" / "__deps__"
    jdk = tmp_path / "jdk-17" / "Contents" / "Home"
    text = policy.describe(derived_hosts=("gw.example",), deps_root=deps, java_home=jdk)
    assert str(deps) in text
    assert "cache" in text.lower()
    assert "JAVA_HOME" in text and str(jdk) in text
    assert "STOP and report" in text
    # deps_root without java_home: the cache is named, JAVA_HOME is not.
    no_jdk = policy.describe(derived_hosts=("gw.example",), deps_root=deps)
    assert str(deps) in no_jdk
    assert "JAVA_HOME" not in no_jdk


@pytest.mark.parametrize("buildenv", [None, config.BuildenvConfig()])
def test_describe_without_buildenv_names_the_public_default_indexes(
    tmp_path: Path, buildenv: config.BuildenvConfig | None
) -> None:
    # Egress is empty so a host in the text can only come from the index sentence.
    policy = config.ResolvedSandboxPolicy()
    text = policy.describe(deps_root=tmp_path / "__deps__", buildenv=buildenv)
    assert "pypi.org" in text
    assert "registry.npmjs.org" in text
    assert "internal" not in text.lower()


def test_describe_names_each_configured_index_host(tmp_path: Path) -> None:
    buildenv = config.BuildenvConfig(
        pypi_index="https://pypi.example.test/simple",
        pypi_extra_indexes=["https://extra.example.test/simple"],
        npm_registry="https://npm.example.test/",
        go_proxy="https://go.example.test/modules/",
    )
    text = config.ResolvedSandboxPolicy().describe(
        deps_root=tmp_path / "__deps__", buildenv=buildenv
    )
    assert "pypi.example.test" in text
    assert "extra.example.test" in text
    assert "npm.example.test" in text
    assert "go.example.test" in text
    assert "internal" not in text.lower()


def test_describe_never_renders_index_url_userinfo(tmp_path: Path) -> None:
    buildenv = config.BuildenvConfig(
        pypi_index="https://alice:s3cr3t@pypi.example.com/simple",
        pypi_extra_indexes=["https://carol:p4ssw0rd@extra.example.com/simple"],
        npm_registry="https://bob:t0k3n@npm.example.com/",
        go_proxy="https://dave:GO-SECRET@go.example.com:8443/private-mirror/",
    )
    text = config.ResolvedSandboxPolicy().describe(
        deps_root=tmp_path / "__deps__", buildenv=buildenv
    )
    assert "pypi.example.com" in text
    assert "extra.example.com" in text
    assert "npm.example.com" in text
    assert "go.example.com" in text
    assert "go.example.com:8443" not in text
    assert "private-mirror" not in text
    for leaked in ("alice", "s3cr3t", "carol", "p4ssw0rd", "bob", "t0k3n", "dave", "GO-SECRET"):
        assert leaked not in text


@pytest.mark.parametrize("separator", [",", "|"])
def test_describe_rejects_go_proxy_lists_without_rendering_secrets(
    tmp_path: Path, separator: str
) -> None:
    from centaur.sandbox.buildenv import BuildEnvError

    buildenv = config.BuildenvConfig(
        go_proxy=f"https://first.example.com/{separator}https://u:GO-SECRET@second.example.com/"
    )
    with pytest.raises(BuildEnvError) as exc:
        config.ResolvedSandboxPolicy().describe(deps_root=tmp_path, buildenv=buildenv)
    assert "GO-SECRET" not in str(exc.value)


def test_describe_without_deps_root_ignores_buildenv() -> None:
    policy = config.ResolvedSandboxPolicy(egress_allow=ARTIFACT_HOSTS, loopback_ports=(0,))
    plain = policy.describe(derived_hosts=("gw.example",))
    buildenv = config.BuildenvConfig(npm_registry="https://npm.example.test/")
    assert policy.describe(derived_hosts=("gw.example",), buildenv=buildenv) == plain
    # Without deps_root there is no build env, so no npm registry is described.
    assert "npm" not in plain


def test_no_artifact_host_is_built_into_any_profile(tmp_path: Path) -> None:
    # centaur builds NO artifact host into egress; a build declares its registries in
    # [sandbox].egress_allow.
    from centaur.config import SandboxConfig

    for profile in ("plan", "implement"):
        assert SandboxConfig().resolve(profile).egress_allow == ()


def test_describe_without_deps_root_is_unchanged() -> None:
    from centaur.config import ResolvedSandboxPolicy

    policy = ResolvedSandboxPolicy(egress_allow=("pypi.org",), loopback_ports=(0, 6379))
    text = policy.describe(derived_hosts=("gw.example",))
    assert text == policy.describe(derived_hosts=("gw.example",), deps_root=None, java_home=None)
    assert "gw.example" in text and "pypi.org" in text
    assert "ephemeral ports" in text and "6379" in text
    assert "STOP and report" in text
    assert "__deps__" not in text
    assert "JAVA_HOME" not in text


def test_minimal_config_leaves_egress_empty(tmp_path: Path) -> None:
    # No artifact host is built in; a minimal config leaves egress empty (operator adds hosts).
    target = tmp_path / "config.toml"
    target.write_text("schema_version = 1\n[llm]\n")
    settings = config.load_settings(target)
    assert settings.sandbox.resolve("implement").egress_allow == ()
    assert settings.sandbox.resolve("plan").egress_allow == ()


def test_sandbox_policy_unions_shared_and_profile_and_validates(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text(
        "[llm]\n"
        "[sandbox]\n"
        'egress_allow = ["shared.example"]\n'
        "loopback_ports = [7000]\n"
        "[sandbox.implement]\n"
        'egress_allow = ["nodejs.org"]\n'
        "allow_all_egress = true\n"
    )
    impl = load_settings(override).sandbox.resolve("implement")
    # Shared defaults union with the profile overlay.
    assert "shared.example" in impl.egress_allow
    assert "nodejs.org" in impl.egress_allow
    assert 7000 in impl.loopback_ports
    assert impl.allow_all_egress is True
    # The shared egress also reaches the plan profile.
    plan = load_settings(override).sandbox.resolve("plan")
    assert plan.egress_allow == ("shared.example",)


def test_sandbox_rejects_bad_egress_entry(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text(
        '[llm]\n[sandbox]\negress_allow = ["*"]\n'  # catch-all is rejected
    )
    with pytest.raises(ConfigError):
        load_settings(override)


def test_sandbox_proxy_worker_threads_defaults_to_the_cap_for_every_profile(
    tmp_path: Path,
) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    sandbox = load_settings(override).sandbox
    for profile in ("plan", "implement"):
        assert sandbox.resolve(profile).proxy_worker_threads == 4


def test_sandbox_proxy_worker_threads_reaches_every_resolved_profile(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n[sandbox]\nproxy_worker_threads = 8\n")
    sandbox = load_settings(override).sandbox
    for profile in ("plan", "implement"):
        assert sandbox.resolve(profile).proxy_worker_threads == 8


@pytest.mark.parametrize("value", ["0", "-1", "65", '"4"'])
def test_sandbox_rejects_bad_proxy_worker_threads(tmp_path: Path, value: str) -> None:
    override = tmp_path / "c.toml"
    override.write_text(f"[llm]\n[sandbox]\nproxy_worker_threads = {value}\n")
    with pytest.raises(ConfigError):
        load_settings(override)


def test_resolved_policy_defaults_to_the_proxy_worker_thread_cap() -> None:
    from centaur.config import DEFAULT_PROXY_WORKER_THREADS, ResolvedSandboxPolicy

    assert ResolvedSandboxPolicy().proxy_worker_threads == DEFAULT_PROXY_WORKER_THREADS


def test_resolved_policy_describe_renders_protocol() -> None:
    from centaur.config import ResolvedSandboxPolicy

    policy = ResolvedSandboxPolicy(egress_allow=("pypi.org",), loopback_ports=(0, 6379))
    text = policy.describe(derived_hosts=("gw.example",))
    assert "gw.example" in text and "pypi.org" in text
    assert "ephemeral ports" in text and "6379" in text
    assert "STOP and report" in text
    # allow-all collapses the host list to an open-egress note.
    open_text = ResolvedSandboxPolicy(allow_all_egress=True).describe(derived_hosts=("gw",))
    assert "any host" in open_text


def test_context_repos_defaults_to_empty(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("[llm]\n")
    settings = load_settings(path)
    assert settings.context_repos == []


def test_missing_file_raises_missing_config_error(tmp_path: Path) -> None:
    # An absent file is an error naming the resolved path and the configure command.
    missing = tmp_path / "nope.toml"
    with pytest.raises(config.MissingConfigError) as info:
        load_settings(missing)
    assert isinstance(info.value, ConfigError)
    assert issubclass(config.MissingConfigError, ConfigError)
    assert str(missing) in str(info.value)
    assert "centaur configure" in str(info.value)
    assert not missing.exists()


def test_missing_default_path_names_the_xdg_path(tmp_path: Path) -> None:
    env = {"XDG_CONFIG_HOME": str(tmp_path / "xdg")}
    with pytest.raises(config.MissingConfigError) as info:
        load_settings(env=env)
    assert str(config.default_config_path(env)) in str(info.value)
    assert "centaur configure" in str(info.value)
    assert not config.default_config_path(env).exists()


def test_bad_version_error_carries_the_configure_hint(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("schema_version = 2\n[llm]\n")
    with pytest.raises(ConfigError, match="centaur configure"):
        load_settings(bad)


def test_invalid_model_error_carries_the_configure_hint(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('[plan.defaults]\nmodel = "claude-opus-5-5"\n')
    with pytest.raises(ConfigError, match="centaur configure"):
        load_settings(bad)


def test_bad_version_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("schema_version = 2\n[llm]\n")
    with pytest.raises(ConfigError, match="schema_version"):
        load_settings(bad)


def test_missing_llm_table_defaults_to_native(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("schema_version = 1\n")
    settings = load_settings(path)
    assert settings.llm.backend == "native"
    assert settings.llm.gateway is None


def test_default_path_honours_absolute_xdg_only() -> None:
    assert config.default_config_path({"XDG_CONFIG_HOME": "/x"}) == Path("/x/centaur/config.toml")
    relative = config.default_config_path({"XDG_CONFIG_HOME": "rel"})
    assert relative == Path.home() / ".config" / "centaur" / "config.toml"


def test_default_state_dir_honours_absolute_xdg_only() -> None:
    assert config.default_state_dir({"XDG_STATE_HOME": "/s"}) == Path("/s/centaur")
    relative = config.default_state_dir({"XDG_STATE_HOME": "rel"})
    assert relative == Path.home() / ".local" / "state" / "centaur"
    unset = config.default_state_dir({})
    assert unset == Path.home() / ".local" / "state" / "centaur"


def test_state_dir_defaults_to_xdg_state_home(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    assert config.load_settings(override).state_dir == config.default_state_dir()


def test_state_dir_override_wins(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text('state_dir = "/custom/state"\n[llm]\n')
    assert config.load_settings(override).state_dir == Path("/custom/state")


def test_reflect_config_defaults_when_absent(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    settings = load_settings(override)
    reflect = settings.server.reflect
    # The judge inherits [reflect.defaults]: built-in Sonnet, a small request limit, short timeout.
    assert reflect.judge.model is None  # override unset -> inherits the defaults
    assert settings.agent_model("reflect.judge") == "anthropic:claude-sonnet-5-5"
    rc = settings.resolved_model_config("reflect.judge")
    assert rc.timeout_seconds > 0
    assert rc.request_limit > 0
    assert reflect.max_judged_turns > 0
    assert reflect.max_transcript_tokens > 0


def test_reflect_config_overrides(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text(
        '[reflect.defaults]\nmodel = "anthropic:claude-opus-5-5"\ntimeout_seconds = 120\n'
        "request_limit = 7\n"
        "[reflect]\nmax_judged_turns = 3\nmax_transcript_tokens = 5000\n"
        "[llm]\n"
    )
    settings = load_settings(override)
    reflect = settings.server.reflect
    assert reflect.defaults.model == "anthropic:claude-opus-5-5"
    assert settings.agent_model("reflect.judge") == "anthropic:claude-opus-5-5"
    rc = settings.resolved_model_config("reflect.judge")
    assert rc.timeout_seconds == 120
    assert rc.request_limit == 7
    assert reflect.max_judged_turns == 3
    assert reflect.max_transcript_tokens == 5000


def test_reflect_config_is_frozen() -> None:
    from pydantic import ValidationError

    from centaur.config import ReflectConfig

    cfg = ReflectConfig()
    with pytest.raises(ValidationError):
        cfg.model = "anthropic:other"  # type: ignore[misc]


def test_toollog_retention_defaults_to_zero_days(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[llm]\n")
    settings = load_settings(override)
    assert settings.toollog.message_retention_days == 0
    assert settings.server.toollog.message_retention_days == 0


def test_toollog_default_retention_matches_config_default() -> None:
    from centaur import toollog
    from centaur.config import ToollogConfig

    assert toollog.DEFAULT_MESSAGE_RETENTION_DAYS == ToollogConfig().message_retention_days


@pytest.mark.parametrize("days", [0, 1, 14, 90])
def test_toollog_retention_accepts_zero_and_positive(tmp_path: Path, days: int) -> None:
    override = tmp_path / "c.toml"
    override.write_text(f"[toollog]\nmessage_retention_days = {days}\n[llm]\n")
    assert load_settings(override).toollog.message_retention_days == days


def test_toollog_retention_rejects_negative(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text("[toollog]\nmessage_retention_days = -1\n[llm]\n")
    with pytest.raises(ConfigError):
        load_settings(override)


def test_toollog_config_is_frozen() -> None:
    from pydantic import ValidationError

    from centaur.config import ToollogConfig

    cfg = ToollogConfig()
    with pytest.raises(ValidationError):
        cfg.message_retention_days = 3  # type: ignore[misc]


def test_toollog_db_lives_under_state_dir(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text(f'state_dir = "{tmp_path / "state"}"\n[llm]\n')
    settings = load_settings(override)
    assert settings.toollog_db == tmp_path / "state" / "toollog.db"


# --- nested model config (per-tool defaults + per-agent overrides) -------------------------------

# agent id -> the TOML section header the reasoning key goes under.
# Every tool has a per-agent sub-table now, so each key is the [tool.role] sub-table.
_AGENT_EFFORT_KEYS = {
    "plan.planner": "[plan.planner]",
    "plan.reviewer": "[plan.reviewer]",
    "implement.discoverer": "[implement.discoverer]",
    "implement.test_author": "[implement.test_author]",
    "implement.implementer": "[implement.implementer]",
    "implement.reviewer": "[implement.reviewer]",
    "verify.verifier": "[verify.verifier]",
    "reflect.judge": "[reflect.judge]",
}


def _effort_settings(tmp_path: Path, body: str) -> config.Settings:
    target = tmp_path / "c.toml"
    target.write_text("[llm]\n" + body)
    return load_settings(target)


def test_model_config_is_frozen_and_defaults_to_none() -> None:
    from pydantic import ValidationError

    mc = config.ModelConfig()
    assert mc.model is None
    assert mc.reasoning is None
    # The expanded per-turn budget fields also default to None (= inherit).
    for field in (
        mc.request_limit,
        mc.request_soft_fraction,
        mc.tool_retries,
        mc.timeout_seconds,
        mc.loop_window,
        mc.loop_repeated_call_threshold,
        mc.loop_repeated_result_threshold,
        mc.max_file_mib,
        mc.model_attempts,
        mc.model_backoff_seconds,
    ):
        assert field is None
    with pytest.raises(ValidationError):
        mc.model = "anthropic:other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "field",
    [
        "request_limit",
        "request_soft_fraction",
        "tool_retries",
        "timeout_seconds",
        "loop_window",
        "loop_repeated_call_threshold",
        "loop_repeated_result_threshold",
        "max_file_mib",
        "model_attempts",
        "model_backoff_seconds",
    ],
)
def test_model_config_budget_bounds_tolerate_none_but_validate_when_set(field: str) -> None:
    from pydantic import ValidationError

    # None always passes (inherit); a wildly out-of-range value is rejected.
    assert getattr(config.ModelConfig(**{field: None}), field) is None  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        config.ModelConfig(**{field: 10_000_000})  # type: ignore[arg-type]


def test_reasoning_effort_defaults_are_all_none() -> None:
    server = config.ServerSettings()
    assert server.llm.default_reasoning is None
    # [tool.defaults] reasoning is unset (= inherit [llm].default_reasoning).
    assert server.plan.defaults.reasoning is None
    assert server.implement.defaults.reasoning is None
    assert server.verify.defaults.reasoning is None
    assert server.reflect.defaults.reasoning is None
    # Per-agent sub-table reasoning defaults.
    assert server.plan.planner.reasoning is None
    assert server.plan.reviewer.reasoning is None
    assert server.implement.discoverer.reasoning is None
    assert server.implement.reviewer.reasoning is None


def test_nested_model_tables_parse(tmp_path: Path) -> None:
    settings = _effort_settings(
        tmp_path,
        '[plan.defaults]\nmodel = "anthropic:plan-default"\nreasoning = "low"\n'
        '[plan.planner]\nmodel = "anthropic:plan-opus"\n'
        '[plan.reviewer]\nmodel = "anthropic:plan-sonnet"\nreasoning = "medium"\n'
        '[implement.defaults]\nmodel = "anthropic:impl-opus"\n'
        '[implement.reviewer]\nmodel = "anthropic:impl-review"\nreasoning = "high"\n'
        '[verify.defaults]\nmodel = "anthropic:verify-opus"\nreasoning = "medium"\n',
    )
    assert settings.plan.defaults.model == "anthropic:plan-default"
    assert settings.plan.planner.model == "anthropic:plan-opus"
    assert settings.plan.reviewer.model == "anthropic:plan-sonnet"
    assert settings.plan.reviewer.reasoning == "medium"
    assert settings.implement.defaults.model == "anthropic:impl-opus"
    assert settings.implement.reviewer.model == "anthropic:impl-review"
    assert settings.verify.defaults.model == "anthropic:verify-opus"


def test_model_config_budgets_resolve_with_defaults_then_override(tmp_path: Path) -> None:
    # Field-by-field resolution of the EXPANDED budget fields (not just model/reasoning).
    settings = _effort_settings(
        tmp_path,
        "[implement.defaults]\n"
        "request_limit = 200\ntool_retries = 4\ntimeout_seconds = 1800\nmax_file_mib = 1024\n"
        "loop_window = 10\n"
        "[implement.implementer]\nrequest_limit = 321\ntool_retries = 9\n",
    )
    impl = settings.resolved_model_config("implement.implementer")
    # Overrides win.
    assert impl.request_limit == 321
    assert impl.tool_retries == 9
    # Unset fields inherit the defaults.
    assert impl.timeout_seconds == 1800.0
    assert impl.max_file_mib == 1024
    assert impl.loop_window == 10
    # A different agent that overrides nothing uses the defaults throughout.
    disc = settings.resolved_model_config("implement.discoverer")
    assert disc.request_limit == 200
    assert disc.tool_retries == 4


def test_per_agent_budget_override_isolates_to_that_agent(tmp_path: Path) -> None:
    # Set [implement.implementer].request_limit distinct from the default; only the implementer sees
    # it, the other stages keep the default.
    settings = _effort_settings(
        tmp_path,
        "[implement.defaults]\nrequest_limit = 200\n[implement.implementer]\nrequest_limit = 500\n",
    )
    assert settings.resolved_model_config("implement.implementer").request_limit == 500
    for other in ("implement.discoverer", "implement.test_author", "implement.reviewer"):
        assert settings.resolved_model_config(other).request_limit == 200  # type: ignore[arg-type]


def test_implement_reviewer_resolves_to_sonnet_while_others_are_opus(tmp_path: Path) -> None:
    # The deliberate opus->sonnet change: the inner review pass runs the cheaper model.
    settings = _effort_settings(tmp_path, "")
    assert settings.agent_model("implement.reviewer") == "anthropic:claude-sonnet-5-5"
    for coder in ("implement.discoverer", "implement.test_author", "implement.implementer"):
        assert settings.agent_model(coder) == "anthropic:claude-opus-5-5"  # type: ignore[arg-type]


def test_verify_resolves_its_own_budgets_independent_of_implement(tmp_path: Path) -> None:
    # verify does not read [implement]: changing [implement] budgets does NOT change verify's.
    settings = _effort_settings(
        tmp_path,
        "[implement.defaults]\nrequest_limit = 999\ntimeout_seconds = 60\nmax_file_mib = 8\n",
    )
    verify = settings.resolved_model_config("verify.verifier")
    assert verify.request_limit == 200  # verify's own default, untouched by [implement]
    assert verify.timeout_seconds == 7200.0
    assert verify.max_file_mib == 1024
    # verify is independently tunable.
    tuned = _effort_settings(tmp_path / "t" if False else tmp_path, "")
    assert tuned.resolved_model_config("verify.verifier").request_limit == 200


def test_verify_budgets_are_independently_tunable(tmp_path: Path) -> None:
    settings = _effort_settings(
        tmp_path, "[verify.defaults]\nrequest_limit = 77\ntimeout_seconds = 90\n"
    )
    verify = settings.resolved_model_config("verify.verifier")
    assert verify.request_limit == 77
    assert verify.timeout_seconds == 90.0
    # implement is unaffected.
    assert settings.resolved_model_config("implement.implementer").request_limit == 200


def test_soft_fraction_and_hard_limit_resolve_independently(tmp_path: Path) -> None:
    # A sub-table may set the hard limit and inherit the fraction (or vice versa); the soft limit
    # is derived after both are resolved.
    settings = _effort_settings(
        tmp_path,
        "[implement.defaults]\nrequest_soft_fraction = 0.5\n"
        "[implement.implementer]\nrequest_limit = 50\n",
    )
    rc = settings.resolved_model_config("implement.implementer")
    assert rc.request_limit == 50
    assert rc.request_soft_limit == 25


def test_reasoning_effort_type_lists_the_canonical_values() -> None:
    from typing import get_args

    assert set(get_args(config.ReasoningEffort)) == {
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }


@pytest.mark.parametrize(
    "body",
    [
        '[plan.defaults]\nreasoning = "hihg"\n',
        '[llm]\ndefault_reasoning = "invalid"\n',
        '[implement.defaults]\nreasoning = "HIGH"\n',
        '[verify.defaults]\nreasoning = "extreme"\n',
        '[reflect.defaults]\nreasoning = "lo"\n',
        '[plan.reviewer]\nreasoning = "hi"\n',
        '[implement.reviewer]\nreasoning = "huge"\n',
    ],
)
def test_invalid_reasoning_effort_is_rejected_at_load(tmp_path: Path, body: str) -> None:
    target = tmp_path / "c.toml"
    if body.startswith("[llm]"):
        target.write_text("[llm]\n" + body.removeprefix("[llm]\n"))
    else:
        target.write_text("[llm]\n" + body)
    with pytest.raises(ConfigError):
        load_settings(target)


def test_valid_reasoning_efforts_load(tmp_path: Path) -> None:
    target = tmp_path / "c.toml"
    target.write_text(
        '[llm]\ndefault_reasoning = "medium"\n'
        '[plan.planner]\nreasoning = "high"\n'
        '[plan.reviewer]\nreasoning = "low"\n'
        '[implement.defaults]\nreasoning = "xhigh"\n'
        '[reflect.defaults]\nreasoning = "minimal"\n'
    )
    settings = load_settings(target)
    assert settings.llm.default_reasoning == "medium"
    assert settings.effective_reasoning("plan.planner") == "high"
    assert settings.effective_reasoning("plan.reviewer") == "low"
    assert settings.effective_reasoning("implement.discoverer") == "xhigh"
    assert settings.effective_reasoning("reflect.judge") == "minimal"


def test_verify_table_loads_model_and_reasoning(tmp_path: Path) -> None:
    settings = _effort_settings(
        tmp_path, '[verify.defaults]\nmodel = "anthropic:claude-sonnet-5-5"\nreasoning = "max"\n'
    )
    assert settings.agent_model("verify.verifier") == "anthropic:claude-sonnet-5-5"
    assert settings.effective_reasoning("verify.verifier") == "max"
    # verify's config is independent of [implement].
    assert settings.agent_model("implement.discoverer") == "anthropic:claude-opus-5-5"


def test_verify_table_defaults_when_absent(tmp_path: Path) -> None:
    settings = _effort_settings(tmp_path, "")
    assert settings.agent_model("verify.verifier") == "anthropic:claude-opus-5-5"
    assert settings.verify.verifier.reasoning is None
    assert settings.effective_reasoning("verify.verifier") is None


def test_agent_model_resolution_precedence(tmp_path: Path) -> None:
    # agent override > tool default (populated), resolved per agent.
    settings = _effort_settings(
        tmp_path,
        '[implement.defaults]\nmodel = "anthropic:impl-tool"\n'
        '[implement.reviewer]\nmodel = "anthropic:impl-review"\n',
    )
    assert settings.agent_model("implement.reviewer") == "anthropic:impl-review"  # agent override
    assert settings.agent_model("implement.discoverer") == "anthropic:impl-tool"  # tool default
    # With neither set, the built-in default stands.
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    bare = _effort_settings(bare_dir, "")
    assert bare.agent_model("implement.discoverer") == "anthropic:claude-opus-5-5"
    assert (
        bare.agent_model("plan.reviewer") == "anthropic:claude-sonnet-5-5"
    )  # preserved reviewer default


@pytest.mark.parametrize("agent", list(_AGENT_EFFORT_KEYS))
def test_effective_reasoning_is_none_with_nothing_configured(tmp_path: Path, agent: str) -> None:
    settings = _effort_settings(tmp_path, "")
    assert settings.effective_reasoning(agent) is None  # type: ignore[arg-type]


@pytest.mark.parametrize("agent", list(_AGENT_EFFORT_KEYS))
def test_effective_reasoning_inherits_the_llm_default(tmp_path: Path, agent: str) -> None:
    settings = _effort_settings(tmp_path, 'default_reasoning = "low"\n')
    assert settings.effective_reasoning(agent) == "low"  # type: ignore[arg-type]


@pytest.mark.parametrize("agent", list(_AGENT_EFFORT_KEYS))
def test_effective_reasoning_agent_field_wins(tmp_path: Path, agent: str) -> None:
    section = _AGENT_EFFORT_KEYS[agent]
    # The agent field is used whether or not a global default is set, and overrides it.
    alone = tmp_path / "alone"
    alone.mkdir()
    settings = _effort_settings(alone, f'{section}\nreasoning = "high"\n')
    assert settings.effective_reasoning(agent) == "high"  # type: ignore[arg-type]

    both = tmp_path / "both"
    both.mkdir()
    settings = _effort_settings(both, f'default_reasoning = "low"\n{section}\nreasoning = "high"\n')
    assert settings.effective_reasoning(agent) == "high"  # type: ignore[arg-type]


def test_reasoning_tool_default_inherited_by_every_agent(tmp_path: Path) -> None:
    # A [implement.defaults].reasoning is the default for every implement agent.
    settings = _effort_settings(tmp_path, '[implement.defaults]\nreasoning = "low"\n')
    for role in ("discoverer", "test_author", "implementer", "reviewer"):
        agent = f"implement.{role}"
        assert settings.effective_reasoning(agent) == "low"  # type: ignore[arg-type]


def test_reasoning_agent_override_beats_tool_default(tmp_path: Path) -> None:
    # An agent sub-table's reasoning beats the defaults for that agent only.
    settings = _effort_settings(
        tmp_path,
        '[implement.defaults]\nreasoning = "low"\n[implement.reviewer]\nreasoning = "high"\n',
    )
    assert settings.effective_reasoning("implement.reviewer") == "high"
    assert settings.effective_reasoning("implement.discoverer") == "low"
    # Same precedence for model.
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    model_settings = _effort_settings(
        model_dir,
        '[implement.defaults]\nmodel = "anthropic:tool"\n'
        '[implement.reviewer]\nmodel = "anthropic:ag"\n',
    )
    assert model_settings.agent_model("implement.reviewer") == "anthropic:ag"
    assert model_settings.agent_model("implement.implementer") == "anthropic:tool"


def test_effective_reasoning_only_overrides_the_agent_that_sets_it(tmp_path: Path) -> None:
    settings = _effort_settings(
        tmp_path, 'default_reasoning = "medium"\n[plan.planner]\nreasoning = "high"\n'
    )
    assert settings.effective_reasoning("plan.planner") == "high"
    assert settings.effective_reasoning("plan.reviewer") == "medium"
    assert settings.effective_reasoning("implement.discoverer") == "medium"
    assert settings.effective_reasoning("verify.verifier") == "medium"


# --- transient model-gateway retry policy (model_attempts / model_backoff_seconds) ---------------

_ALL_AGENTS = tuple(config._AGENT_TABLES)


def test_model_retry_policy_resolves_to_one_shared_builtin_default_for_every_agent(
    tmp_path: Path,
) -> None:
    settings = _effort_settings(tmp_path, "")
    resolved = [settings.resolved_model_config(a) for a in _ALL_AGENTS]
    attempts = {rc.model_attempts for rc in resolved}
    backoff = {rc.model_backoff_seconds for rc in resolved}
    # One built-in default, consistent across every tool (plan/implement/verify/reflect).
    assert len(attempts) == 1 and len(backoff) == 1
    (default_attempts,) = attempts
    (default_backoff,) = backoff
    assert isinstance(default_attempts, int) and default_attempts >= 2  # retries are on by default
    assert isinstance(default_backoff, float) and default_backoff > 0
    for baseline in (
        config._plan_defaults_baseline(),
        config._coder_defaults_baseline(),
        config._judge_defaults_baseline(),
    ):
        assert baseline.model_attempts == default_attempts
        assert baseline.model_backoff_seconds == default_backoff


def test_model_retry_tool_default_and_per_agent_override_win(tmp_path: Path) -> None:
    settings = _effort_settings(
        tmp_path,
        "[plan.defaults]\nmodel_attempts = 6\nmodel_backoff_seconds = 3.5\n"
        "[plan.reviewer]\nmodel_attempts = 2\n"
        "[reflect.judge]\nmodel_backoff_seconds = 0.5\n",
    )
    planner = settings.resolved_model_config("plan.planner")
    assert (planner.model_attempts, planner.model_backoff_seconds) == (6, 3.5)
    reviewer = settings.resolved_model_config("plan.reviewer")
    assert (reviewer.model_attempts, reviewer.model_backoff_seconds) == (2, 3.5)
    judge = settings.resolved_model_config("reflect.judge")
    assert judge.model_backoff_seconds == 0.5
    assert judge.model_attempts == config._judge_defaults_baseline().model_attempts
    # A partial [plan.defaults] keeps the other plan built-ins (timeout) populated.
    assert planner.timeout_seconds == 2400.0


def test_model_attempts_one_is_a_single_attempt(tmp_path: Path) -> None:
    settings = _effort_settings(tmp_path, "[verify.defaults]\nmodel_attempts = 1\n")
    assert settings.resolved_model_config("verify.verifier").model_attempts == 1


@pytest.mark.parametrize(
    "body",
    [
        "[plan.defaults]\nmodel_attempts = -1\n",
        "[plan.defaults]\nmodel_attempts = 0\n",
        "[plan.defaults]\nmodel_attempts = 11\n",
        "[implement.implementer]\nmodel_backoff_seconds = 0\n",
        "[implement.implementer]\nmodel_backoff_seconds = 61\n",
    ],
)
def test_model_retry_fields_reject_out_of_range_values(tmp_path: Path, body: str) -> None:
    target = tmp_path / "c.toml"
    target.write_text("[llm]\n" + body)
    with pytest.raises((ConfigError, ValueError)):
        load_settings(target)


# --- model backends: native (provider-prefixed ids) vs gateway (bare ids at one URL) -------------


def _llm_settings(tmp_path: Path, body: str) -> config.Settings:
    target = tmp_path / "c.toml"
    target.write_text(body)
    return load_settings(target)


def test_defaults_are_native_with_provider_prefixed_tiered_models(tmp_path: Path) -> None:
    settings = _llm_settings(tmp_path, "schema_version = 1\n")
    assert settings.llm.backend == "native"
    assert settings.llm.gateway is None
    for agent in (
        "plan.planner",
        "implement.discoverer",
        "implement.test_author",
        "implement.implementer",
        "verify.verifier",
    ):
        assert settings.agent_model(agent) == "anthropic:claude-opus-5-5", agent  # type: ignore[arg-type]
    for agent in ("plan.reviewer", "implement.reviewer", "reflect.judge"):
        assert settings.agent_model(agent) == "anthropic:claude-sonnet-5-5", agent  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("body", "agent"),
    [
        ('[plan.defaults]\nmodel = "claude-opus-5-5"\n', "plan.planner"),
        ('[implement.reviewer]\nmodel = "claude-sonnet-5-5"\n', "implement.reviewer"),
        ('[reflect.judge]\nmodel = "gpt-5.6"\n', "reflect.judge"),
        ('[verify.defaults]\nmodel = "claude-opus-5-5"\n', "verify.verifier"),
    ],
)
def test_native_rejects_a_bare_model_id_naming_the_agent(
    tmp_path: Path, body: str, agent: str
) -> None:
    with pytest.raises(ConfigError, match="provider-prefixed") as info:
        _llm_settings(tmp_path, body)
    assert agent in str(info.value)
    assert "anthropic:claude-opus-5-5" in str(info.value)


# --- [llm] clean break: rejected keys name the key and point at `centaur configure` --------------


@pytest.mark.parametrize(
    ("body", "key"),
    [
        (
            '[llm]\nbackend = "native"\n[llm.gateway]\nbase_url = "https://gw.example/v1"\n',
            "llm.gateway",
        ),
        (
            '[llm]\nbackend = "gateway"\n[llm.gateway]\nbase_url = "https://gw.example/v1"\n'
            '[llm.openai]\napi_key_command = "printf tok"\n',
            "llm.openai",
        ),
        ('[llm]\nbackend = "gateway"\n', "llm.gateway"),
        ('[llm]\nbackend = "openai_compatible"\n', "backend"),
    ],
    ids=[
        "gateway-table-under-native",
        "provider-table-under-gateway",
        "gateway-without-gateway-table",
        "invalid-backend",
    ],
)
def test_llm_clean_break_rejections_name_the_key_and_configure(
    tmp_path: Path, body: str, key: str
) -> None:
    with pytest.raises(ConfigError) as info:
        _llm_settings(tmp_path, body)
    assert key in str(info.value)
    assert "centaur configure" in str(info.value)


@pytest.mark.parametrize(
    "body",
    [
        '[llm]\nbase_url = "https://gw.example/v1"\n',
        '[llm]\napi_key_command = "printf tok"\n',
    ],
    ids=["flat-base_url", "flat-api_key_command"],
)
def test_flat_llm_keys_are_ignored_under_the_native_backend(tmp_path: Path, body: str) -> None:
    settings = _llm_settings(tmp_path, body)
    assert settings.llm.backend == "native"


def test_gateway_table_rejects_an_unknown_key(tmp_path: Path) -> None:
    body = _GATEWAY_BARE.replace(
        '[llm.gateway]\nbase_url = "https://litellm.example.com/v1"\n',
        '[llm.gateway]\nbase_url = "https://litellm.example.com/v1"\nbase_ulr = "x"\n',
    )
    with pytest.raises(ConfigError, match="base_ulr"):
        _llm_settings(tmp_path, body)


def test_provider_table_rejects_an_unknown_key(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="api_key_cmd"):
        _llm_settings(tmp_path, '[llm.anthropic]\napi_key_cmd = "printf tok"\n')


def test_gateway_table_requires_a_base_url(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="base_url"):
        _llm_settings(
            tmp_path,
            '[llm]\nbackend = "gateway"\n[llm.gateway]\napi_key_command = "printf tok"\n',
        )


def test_native_rejects_an_unsupported_provider_listing_the_supported_ones(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="google") as info:
        _llm_settings(tmp_path, '[plan.defaults]\nmodel = "google:gemini-3-pro"\n')
    for provider in ("anthropic", "openai", "openrouter"):
        assert provider in str(info.value)


def test_native_accepts_each_launch_provider(tmp_path: Path) -> None:
    settings = _llm_settings(
        tmp_path,
        '[plan.defaults]\nmodel = "anthropic:claude-opus-5-5"\n'
        '[implement.defaults]\nmodel = "openai:gpt-5.6"\n'
        '[verify.defaults]\nmodel = "openrouter:anthropic/claude-opus-4.5"\n',
    )
    assert settings.agent_model("plan.planner") == "anthropic:claude-opus-5-5"
    assert settings.agent_model("implement.implementer") == "openai:gpt-5.6"
    assert settings.agent_model("verify.verifier") == "openrouter:anthropic/claude-opus-4.5"


_GATEWAY_BARE = (
    '[llm]\nbackend = "gateway"\n[llm.gateway]\nbase_url = "https://litellm.example.com/v1"\n'
    '[plan.defaults]\nmodel = "claude-opus-5-5"\n'
    '[implement.defaults]\nmodel = "claude-opus-5-5"\n'
    '[verify.defaults]\nmodel = "claude-opus-5-5"\n'
    '[reflect.defaults]\nmodel = "claude-sonnet-5-5"\n'
    '[plan.reviewer]\nmodel = "claude-sonnet-5-5"\n'
    '[implement.reviewer]\nmodel = "llama3:8b"\n'
)


def test_gateway_accepts_bare_ids_including_a_colon_tag(tmp_path: Path) -> None:
    settings = _llm_settings(tmp_path, _GATEWAY_BARE)
    assert settings.llm.backend == "gateway"
    assert settings.agent_model("plan.planner") == "claude-opus-5-5"
    assert settings.agent_model("implement.reviewer") == "llama3:8b"


@pytest.mark.parametrize(
    "prefixed",
    ["anthropic:claude-opus-5-5", "openai:gpt-5.6", "openrouter:anthropic/claude-opus-4.5"],
)
def test_gateway_rejects_a_provider_prefixed_id(tmp_path: Path, prefixed: str) -> None:
    body = _GATEWAY_BARE.replace('[verify.defaults]\nmodel = "claude-opus-5-5"', "") + (
        f'[verify.defaults]\nmodel = "{prefixed}"\n'
    )
    with pytest.raises(ConfigError, match="bare") as info:
        _llm_settings(tmp_path, body)
    assert "verify.verifier" in str(info.value)


def test_gateway_rejects_the_builtin_prefixed_defaults(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="bare"):
        _llm_settings(
            tmp_path,
            '[llm]\nbackend = "gateway"\n[llm.gateway]\nbase_url = "https://gw.example"\n',
        )


_GATEWAY_NO_TABLE = _GATEWAY_BARE.replace(
    '[llm.gateway]\nbase_url = "https://litellm.example.com/v1"\n', ""
)


def test_gateway_without_a_gateway_table_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"llm\.gateway") as info:
        _llm_settings(tmp_path, _GATEWAY_NO_TABLE)
    assert "centaur configure" in str(info.value)


def test_gateway_url_comes_from_the_gateway_table(tmp_path: Path) -> None:
    settings = _llm_settings(tmp_path, _GATEWAY_BARE)
    assert settings.llm.gateway is not None
    assert settings.llm.gateway.base_url == "https://litellm.example.com/v1"
    assert settings.gateway_url == "https://litellm.example.com/v1"
    assert settings.model_hosts == ("litellm.example.com",)


# --- dynamic egress: the union of the configured models' provider hosts --------------------------


def test_model_hosts_for_all_anthropic_native_is_only_anthropic(tmp_path: Path) -> None:
    assert _llm_settings(tmp_path, "[llm]\n").model_hosts == ("api.anthropic.com",)


def test_model_hosts_is_the_deduplicated_union_of_providers(tmp_path: Path) -> None:
    settings = _llm_settings(
        tmp_path,
        '[plan.defaults]\nmodel = "anthropic:claude-opus-5-5"\n'
        '[plan.reviewer]\nmodel = "openai:gpt-5.6"\n'
        '[implement.defaults]\nmodel = "openrouter:anthropic/claude-opus-4.5"\n'
        '[implement.reviewer]\nmodel = "openai:gpt-5.6-mini"\n',
    )
    hosts = settings.model_hosts
    assert set(hosts) == {"api.anthropic.com", "api.openai.com", "openrouter.ai"}
    assert len(hosts) == len(set(hosts))


def test_model_hosts_for_gateway_is_the_config_url_host(tmp_path: Path) -> None:
    assert _llm_settings(tmp_path, _GATEWAY_BARE).model_hosts == ("litellm.example.com",)


# --- per-provider credentials: environment variable ONLY, parent-side ----------------------------

_PROVIDER_KEY_ENVS = {
    "gateway": "LLM_GATEWAY_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


@pytest.mark.parametrize(("provider", "var"), list(_PROVIDER_KEY_ENVS.items()))
def test_model_api_key_reads_the_provider_env_var(
    path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, var: str
) -> None:
    monkeypatch.setenv(var, f"sk-{provider}")
    assert load_settings(path).model_api_key(provider) == f"sk-{provider}"


@pytest.mark.parametrize(("provider", "var"), list(_PROVIDER_KEY_ENVS.items()))
def test_model_api_key_missing_env_names_the_var(path: Path, provider: str, var: str) -> None:
    with pytest.raises(SecretNotFoundError, match=var):
        load_settings(path).model_api_key(provider)


def test_model_api_key_blank_env_is_missing(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    with pytest.raises(SecretNotFoundError, match="ANTHROPIC_API_KEY"):
        load_settings(path).model_api_key("anthropic")


def test_model_turn_native_carries_descriptor_key_and_no_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    settings = _llm_settings(tmp_path, '[plan.planner]\nreasoning = "high"\n')
    mt = settings.model_turn("plan.planner")
    assert mt.descriptor == {
        "model_id": "anthropic:claude-opus-5-5",
        "backend": "native",
        "thinking": "high",
    }
    assert mt.base_url is None
    assert mt.api_key == "sk-ant"


_MODEL_BLOCK_BUDGET_KEYS = {
    "request_limit",
    "soft_request_limit",
    "warning_start",
    "tool_retries",
    "timeout_seconds",
    "loop_window",
    "loop_repeated_call_threshold",
    "loop_repeated_result_threshold",
    "model_attempts",
    "model_backoff_seconds",
}


@pytest.mark.parametrize("agent", sorted(config._AGENT_TABLES))
def test_turn_budget_builds_the_model_block_and_turn_kwargs_from_the_resolved_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: str
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    settings = _llm_settings(tmp_path, "")
    mt = settings.model_turn(agent)  # type: ignore[arg-type]
    budget = settings.turn_budget(agent, mt)  # type: ignore[arg-type]
    rc = settings.resolved_model_config(agent)  # type: ignore[arg-type]
    block = budget.model_block
    assert {k: block[k] for k in mt.descriptor} == mt.descriptor
    assert set(block) == set(mt.descriptor) | _MODEL_BLOCK_BUDGET_KEYS
    assert block["request_limit"] == rc.request_limit
    assert block["soft_request_limit"] == rc.request_soft_limit
    assert block["warning_start"] == rc.warning_start
    assert block["tool_retries"] == rc.tool_retries
    assert block["timeout_seconds"] == rc.timeout_seconds
    assert block["loop_window"] == rc.loop_window
    assert block["loop_repeated_call_threshold"] == rc.loop_repeated_call_threshold
    assert block["loop_repeated_result_threshold"] == rc.loop_repeated_result_threshold
    assert block["model_attempts"] == rc.model_attempts
    assert block["model_backoff_seconds"] == rc.model_backoff_seconds
    assert "sk-ant" not in repr(block)
    assert budget.turn_kwargs == {
        "timeout_seconds": rc.timeout_seconds,
        "max_file_size_bytes": rc.max_file_mib * 1024 * 1024,
    }


def test_model_turn_gateway_carries_url_and_gateway_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "sk-gw")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-wrong")
    mt = _llm_settings(tmp_path, _GATEWAY_BARE).model_turn("implement.reviewer")
    assert mt.descriptor == {"model_id": "llama3:8b", "backend": "gateway", "thinking": None}
    assert mt.base_url == "https://litellm.example.com/v1"
    assert mt.api_key == "sk-gw"


# --- no dead transport config; docs describe the provider-backend design --------------------------

_REPO = Path(__file__).resolve().parents[1]


# --- [buildenv]: configurable package indexes (default public) -----------------------------------


def test_buildenv_defaults_to_public_indexes(tmp_path: Path) -> None:
    be = _llm_settings(tmp_path, "[llm]\n").buildenv
    assert be.pypi_index is None
    assert be.pypi_extra_indexes == []
    assert be.npm_registry is None
    assert be.go_proxy is None


def test_buildenv_parses_configured_indexes(tmp_path: Path) -> None:
    override = tmp_path / "c.toml"
    override.write_text(
        "[llm]\n[buildenv]\n"
        'pypi_index = "https://mirror.example/pypi/simple"\n'
        'pypi_extra_indexes = ["https://extra.example/pypi/simple"]\n'
        'npm_registry = "https://mirror.example/npm/"\n'
        'go_proxy = "https://mirror.example/go/"\n'
    )
    be = load_settings(override).buildenv
    assert be.pypi_index == "https://mirror.example/pypi/simple"
    assert be.pypi_extra_indexes == ["https://extra.example/pypi/simple"]
    assert be.npm_registry == "https://mirror.example/npm/"
    assert be.go_proxy == "https://mirror.example/go/"


def test_buildenv_flows_into_prepare_build_env(tmp_path: Path) -> None:
    # The [buildenv] values become the PackageIndexes on the resolved BuildEnv (used by the turn).
    from centaur.sandbox import buildenv as be_mod

    override = tmp_path / "c.toml"
    override.write_text(
        "[llm]\n[buildenv]\n"
        'pypi_index = "https://mirror.example/pypi/simple"\n'
        'npm_registry = "https://mirror.example/npm/"\n'
        'go_proxy = "https://mirror.example/go/"\n'
    )
    settings = load_settings(override)
    worktree = tmp_path / "wt"
    worktree.mkdir()
    build = be_mod.prepare_build_env(settings, worktree, "repo")
    assert build.package_indexes.pypi_index == "https://mirror.example/pypi/simple"
    assert build.package_indexes.npm_registry == "https://mirror.example/npm/"
    assert build.package_indexes.go_proxy == "https://mirror.example/go/"


# --- [llm.<provider>].api_key_command: per-provider parent-side key commands --------------------


def test_api_key_command_defaults_to_unset(tmp_path: Path) -> None:
    llm = _llm_settings(tmp_path, "[llm]\n").llm
    for provider in ("anthropic", "openai", "openrouter", "gateway"):
        assert llm.key_command(provider) is None, provider


@pytest.mark.parametrize(
    ("body", "provider", "var"),
    [
        ('[llm.anthropic]\napi_key_command = "{command}"\n', "anthropic", "ANTHROPIC_API_KEY"),
        ('[llm.openai]\napi_key_command = "{command}"\n', "openai", "OPENAI_API_KEY"),
        ('[llm.openrouter]\napi_key_command = "{command}"\n', "openrouter", "OPENROUTER_API_KEY"),
        (
            _GATEWAY_BARE.replace(
                'base_url = "https://litellm.example.com/v1"\n',
                'base_url = "https://litellm.example.com/v1"\napi_key_command = "{command}"\n',
            ),
            "gateway",
            "LLM_GATEWAY_API_KEY",
        ),
    ],
)
def test_provider_api_key_command_stdout_wins_over_its_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, provider: str, var: str
) -> None:
    monkeypatch.setenv(var, "sk-from-env")
    command = "printf '  tok-123\\n'"
    settings = _llm_settings(tmp_path, body.replace("{command}", command))
    assert settings.llm.key_command(provider) == "printf '  tok-123\n'"
    assert settings.model_api_key(provider) == "tok-123"
    assert settings.model_key_source(provider) == "api_key_command"


def test_each_provider_resolves_its_own_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A command for one provider is never handed to another: mixed-provider configs work.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anthropic-env")
    settings = _llm_settings(
        tmp_path,
        "[llm.anthropic]\napi_key_command = \"printf 'tok-anthropic'\"\n"
        '[plan.defaults]\nmodel = "anthropic:claude-opus-5-5"\n'
        '[implement.defaults]\nmodel = "openai:gpt-6.2-sol"\n',
    )
    assert settings.model_api_key("anthropic") == "tok-anthropic"
    assert settings.model_api_key("openai") == "sk-openai-env"
    assert settings.model_key_source("anthropic") == "api_key_command"
    assert settings.model_key_source("openai") == "env OPENAI_API_KEY"
    with pytest.raises(SecretNotFoundError, match="OPENROUTER_API_KEY"):
        settings.model_api_key("openrouter")
    assert settings.model_turn("plan.planner").api_key == "tok-anthropic"
    assert settings.model_turn("implement.implementer").api_key == "sk-openai-env"


def test_gateway_api_key_command_resolves_the_gateway_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_GATEWAY_API_KEY", "sk-gw-env")
    body = _GATEWAY_BARE.replace(
        'base_url = "https://litellm.example.com/v1"\n',
        'base_url = "https://litellm.example.com/v1"\napi_key_command = "printf \'tok-gw\'"\n',
    )
    settings = _llm_settings(tmp_path, body)
    assert settings.model_api_key("gateway") == "tok-gw"
    assert settings.model_turn("plan.planner").api_key == "tok-gw"


@pytest.mark.parametrize(("provider", "var"), list(_PROVIDER_KEY_ENVS.items()))
def test_model_key_source_names_the_env_var_without_a_command(
    path: Path, provider: str, var: str
) -> None:
    assert load_settings(path).model_key_source(provider) == f"env {var}"


def test_api_key_command_nonzero_exit_names_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    settings = _llm_settings(
        tmp_path, '[llm.anthropic]\napi_key_command = "echo leaked-key; exit 3"\n'
    )
    with pytest.raises(SecretNotFoundError, match="exit 3") as info:
        settings.model_api_key("anthropic")
    # The command is named; the command's stdout is never echoed back.
    assert "echo leaked-key; exit 3" in str(info.value)
    assert str(info.value).count("leaked-key") == 1


def test_api_key_command_empty_output_names_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    settings = _llm_settings(tmp_path, "[llm.openai]\napi_key_command = \"printf '  \\\\n'\"\n")
    with pytest.raises(SecretNotFoundError) as info:
        settings.model_api_key("openai")
    command = settings.llm.key_command("openai")
    assert command is not None
    assert command in str(info.value)


def test_api_key_command_does_not_mask_an_unknown_provider(tmp_path: Path) -> None:
    settings = _llm_settings(tmp_path, "[llm.anthropic]\napi_key_command = \"printf 'tok'\"\n")
    with pytest.raises(ConfigError, match="unknown model provider"):
        settings.model_api_key("google")


def test_api_key_command_unset_falls_back_to_the_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _llm_settings(tmp_path, "[llm]\n")
    assert settings.llm.key_command("anthropic") is None
    with pytest.raises(SecretNotFoundError, match="ANTHROPIC_API_KEY"):
        settings.model_api_key("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    assert settings.model_api_key("anthropic") == "sk-env"


@pytest.mark.parametrize("table", ["anthropic", "openai", "openrouter"])
def test_api_key_command_empty_string_is_rejected(tmp_path: Path, table: str) -> None:
    with pytest.raises(ConfigError):
        _llm_settings(tmp_path, f'[llm.{table}]\napi_key_command = ""\n')


# --- [identities."<host>[/<org>]"]: per-org identity profiles ------------------------------------


def _identities_settings(tmp_path: Path, tables: str) -> config.Settings:
    target = tmp_path / "config.toml"
    target.write_text(DOCUMENT + tables)
    return load_settings(target)


def test_a_document_without_identities_has_no_profiles(path: Path) -> None:
    assert load_settings(path).identities == {}


def test_identity_profiles_load_with_any_subset_of_fields(tmp_path: Path) -> None:
    settings = _identities_settings(
        tmp_path,
        '\n[identities."github.com/salesforce-misc"]\n'
        'gh_token_command = "gh auth token --hostname github.com --user someone"\n'
        'ssh_key = "~/.ssh/id_ed25519_public"\n'
        'user_name = "Some One"\n'
        'user_email = "someone@example.com"\n'
        'signing_key = "ABCDEF"\n'
        '\n[identities."github.com"]\n'
        'user_email = "default@example.com"\n'
        '\n[identities."git.example.com/team"]\n'
        'ssh_command = "ssh -F /dev/null"\n',
    )
    profiles = settings.identities
    assert set(profiles) == {"github.com/salesforce-misc", "github.com", "git.example.com/team"}
    full = profiles["github.com/salesforce-misc"]
    assert full.gh_token_command == "gh auth token --hostname github.com --user someone"
    assert full.ssh_key == "~/.ssh/id_ed25519_public"
    assert full.ssh_command is None
    assert (full.user_name, full.user_email, full.signing_key) == (
        "Some One",
        "someone@example.com",
        "ABCDEF",
    )
    host_default = profiles["github.com"]
    assert host_default.user_email == "default@example.com"
    assert host_default.gh_token_command is None and host_default.ssh_key is None
    assert profiles["git.example.com/team"].ssh_command == "ssh -F /dev/null"


def test_identity_keys_are_matched_case_insensitively(tmp_path: Path) -> None:
    settings = _identities_settings(
        tmp_path, '\n[identities."GitHub.com/Salesforce-Misc"]\nuser_name = "x"\n'
    )
    assert set(settings.identities) == {"github.com/salesforce-misc"}


def test_identity_keys_colliding_after_lowercasing_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        _identities_settings(
            tmp_path,
            '\n[identities."github.com/Acme"]\nuser_name = "a"\n'
            '\n[identities."github.com/acme"]\nuser_name = "b"\n',
        )


@pytest.mark.parametrize("key", ["github.com/a/b", "-x", "", "github.com/", "/acme", "a b"])
def test_identity_key_that_is_not_host_or_host_org_is_a_config_error(
    tmp_path: Path, key: str
) -> None:
    with pytest.raises(ConfigError):
        _identities_settings(tmp_path, f'\n[identities."{key}"]\nuser_name = "x"\n')


@pytest.mark.parametrize(
    "body",
    [
        'ssh_key = "~/.ssh/k"\nssh_command = "ssh -i k"\n',
        'user_name = ""\n',
        'gh_token_command = "   "\n',
        'ssh_key = ""\n',
        'signing_key = " "\n',
        'user_mail = "typo@example.com"\n',
    ],
    ids=["ssh-key-and-command", "empty", "whitespace-command", "empty-key", "blank", "unknown"],
)
def test_invalid_identity_profile_is_a_config_error(tmp_path: Path, body: str) -> None:
    with pytest.raises(ConfigError):
        _identities_settings(tmp_path, f'\n[identities."github.com/acme"]\n{body}')


def test_run_secret_command_returns_the_stripped_output() -> None:
    assert config.run_secret_command("printf '  tok-123 \\n'", label="the label") == "tok-123"


@pytest.mark.parametrize(
    "command",
    [
        "echo LEAKED-OUT; echo LEAKED-ERR >&2; exit 3",
        "printf ''; echo LEAKED-ERR >&2",
    ],
    ids=["non-zero-exit", "prints-nothing"],
)
def test_run_secret_command_failure_names_the_label_not_the_output(command: str) -> None:
    with pytest.raises(SecretNotFoundError) as info:
        config.run_secret_command(command, label='identity "github.com/acme" gh_token_command')
    message = str(info.value)
    assert 'identity "github.com/acme" gh_token_command' in message
    assert "LEAKED" not in message
    if "exit 3" in command:
        assert "3" in message
