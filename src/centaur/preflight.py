"""Readiness checks run before the first factory call.

Surfaces configuration, credential, model, and tooling problems up front so a workflow does not
fail deep inside the graph (for example with a runtime 403 on a mistyped ``[plan.planner].model``).
Each check is independent and reported as ``ready``, ``failed``, or ``skipped``.

The model checks are OFFLINE: each agent's resolved model id is validated against
``[llm].backend`` (:meth:`Settings.validate_models`) and reported as ``<id> -> <provider> via
<backend>``; no model endpoint is called. Agents sharing a report key are deduped, so the three
implement coder agents (discoverer/test_author/implementer) report once under ``impl_model`` (the
implement reviewer runs a cheaper model, so it has its own ``impl_review_model`` key). The
credential check (``model_api_key``) resolves the key of every DISTINCT provider in use
(:meth:`Settings.model_api_key`), reporting ``from env <VAR>`` / ``missing env <VAR>``, or
``from api_key_command`` when that provider's ``[llm.<provider>].api_key_command`` (or
``[llm.gateway].api_key_command``) is set (it runs parent-side) — never the value. The
``llm_backend`` check reports the backend (native, or the gateway's ``[llm.gateway].base_url``).

The ``build_credentials`` check lists the proxy credential routes the host build configs would
yield (host, path prefix, ecosystem, credential kind; hosts outside the ``implement`` egress
allow-list as dropped) and the worktree markers that gate each ecosystem, never a value.

The ``host`` check reports the detected host profile (OS and toolchain providers; see
:mod:`centaur.sandbox.host`). An unrecognized Linux distro still runs, on the generic Linux profile,
and is reported ``ready`` with a warning.

A missing or invalid config file (:class:`MissingConfigError` / :class:`ConfigError`) makes the
report not-ready with that message under ``config``; preflight never writes a config file
(``centaur configure`` does).

Every check above is offline by default. The one exception is the opt-in ``check_reasoning``
sentinel (off unless requested): for each distinct (agent model, reasoning effort) pair whose
effort is set and not ``none``, it sends a tiny baseline request with no effort, then the same
request with the effort applied, and fails naming the model and effort when only the latter is
rejected. It runs PARENT-SIDE with the parent-resolved provider key, through the normal
:mod:`centaur.agents.model` build path (``build_model`` + ``model_settings``), so it exercises the
real configured transport. This is a deliberate exception to the invariant that every model call
runs in the sandbox: it is an operator-run readiness probe, not a factory turn, it is tiny, and it
is off by default.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import nono_py
from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from centaur.agents.model import (
    ModelTurnConfig,
    _claude_max_output_tokens,
    build_model,
    model_settings,
)
from centaur.config import (
    _AGENT_TABLES,
    AgentName,
    ConfigError,
    ReasoningEffort,
    ResolvedSandboxPolicy,
    Settings,
    load_settings,
    model_provider,
    run_secret_command,
)
from centaur.sandbox.buildenv import BuildEnvError, host_credential_routes
from centaur.sandbox.buildenv.credentials import routes_for
from centaur.sandbox.buildenv.hostconfig import _ECOSYSTEM_MARKERS
from centaur.sandbox.host import host_profile

CheckStatus = Literal["ready", "failed", "skipped"]


@dataclass(frozen=True)
class CheckResult:
    status: CheckStatus
    detail: str

    def public(self) -> dict[str, str]:
        return {"status": self.status, "detail": self.detail}


# (report key, agent) for every agent model preflight validates, in report order. The report keys
# stay the stable ``*_model`` names a client reads; the agent ids are the nested dotted
# ``tool.role`` keys the resolvers take. Agents sharing a report key are reported once — the
# implement coder agents (discoverer/test_author/implementer) share ``impl_model``.
_AGENT_MODEL_CHECKS: tuple[tuple[str, AgentName], ...] = (
    ("plan_model", "plan.planner"),
    ("review_model", "plan.reviewer"),
    ("impl_model", "implement.discoverer"),
    ("impl_model", "implement.test_author"),
    ("impl_model", "implement.implementer"),
    ("impl_review_model", "implement.reviewer"),
    ("verify_model", "verify.verifier"),
    ("judge_model", "reflect.judge"),
)


# Bound on each reasoning-sentinel request. An explicit timeout also keeps the Anthropic SDK from
# refusing a non-streaming request with a large ``max_tokens``.
_SENTINEL_TIMEOUT_SECONDS = 60.0
_SENTINEL_PROMPT = "Reply with OK."


async def run_preflight(
    *, settings: Settings | None = None, check_reasoning: bool = False
) -> dict[str, object]:
    """Run every readiness check and return a structured, secret-free report.

    ``check_reasoning`` opts in to the live, parent-side reasoning-effort sentinel (see the module
    docstring); without it the ``reasoning`` check is skipped and no model is called.
    """
    results: dict[str, CheckResult] = {}

    if settings is None:
        try:
            settings = load_settings()
        except ConfigError as exc:
            # A missing file (MissingConfigError) or an invalid one: the message names the path
            # and `centaur configure`. Nothing else can be checked without a valid config.
            return {
                "ready": False,
                "checks": {"config": CheckResult("failed", str(exc)).public()},
            }
    results["config"] = CheckResult("ready", f"loaded {settings.path}")
    results["context_repos"] = _context_repos(settings)
    results["sandbox"] = _sandbox()
    results["host"] = _host()
    results["sandbox_policy"] = _sandbox_policy(settings)
    results["tasks"] = _tasks_extension()
    results["observability"] = _observability(settings)
    results["git"] = _executable("git")
    results["gh"] = _executable("gh")
    results["identities"] = _identities(settings)
    results["build_credentials"] = _build_credentials(settings)

    results["llm_backend"] = _llm_backend(settings)
    results["model_api_key"] = _model_api_key(settings)
    results.update(_agent_models(settings))
    results["reasoning"] = await _reasoning(settings, check_reasoning)

    ready = all(result.status != "failed" for result in results.values())
    return {"ready": ready, "checks": {name: r.public() for name, r in results.items()}}


def _context_repos(settings: Settings) -> CheckResult:
    # context_repos is OPTIONAL read-only reference grounding (team handbooks, shared conventions):
    # each entry shallow-cloned read-only per run for the planner/reviewer and the implement
    # discoverer (a failed clone is skipped at run time). Empty is fine and must NOT fail preflight:
    # report it skipped-with-note. When set, surface the list as ready.
    repos = settings.context_repos
    if not repos:
        return CheckResult("skipped", "context_repos not set (optional reference grounding)")
    return CheckResult("ready", ", ".join(repos))


def _sandbox() -> CheckResult:
    if nono_py.is_supported():
        return CheckResult("ready", f"nono supported on {nono_py.support_info().platform}")
    return CheckResult("failed", "nono sandbox is not supported on this platform")


def _host() -> CheckResult:
    """The detected host profile: OS, toolchain providers, and any warnings (never fatal)."""
    try:
        profile = host_profile()
    except Exception as exc:  # noqa: BLE001 - detection problems are reportable, never fatal here
        return CheckResult("failed", f"host detection failed: {type(exc).__name__}: {exc}")
    toolchains = ", ".join(profile.providers[1:]) or "none"
    detail = f"{profile.os_name} ({profile.userland} userland); toolchains: {toolchains}"
    if profile.warnings:
        return CheckResult("ready", f"WARNING: {'; '.join(profile.warnings)}. {detail}")
    return CheckResult("ready", detail)


def _sandbox_policy(settings: Settings) -> CheckResult:
    """Report the resolved plan/implement sandbox egress+loopback profiles before any run.

    Validation of each ``egress_allow`` entry already happened at config load (a bad pattern is a
    ``ConfigError`` there). Here we surface the effective envelope so an operator can see what a run
    can reach without starting one, and WARN (not fail) when a profile opens egress entirely — a
    supported escape hatch that should never be silent. Derived hosts (the model backend hosts, plus
    Phoenix when enabled) are always allowed on top of what is shown. The detail also names the
    shared ``proxy_worker_threads`` cap applied at each nono proxy start.
    """
    try:
        plan = settings.sandbox.resolve("plan")
        impl = settings.sandbox.resolve("implement")
    except Exception as exc:  # noqa: BLE001 - any resolution error is reportable, never fatal here
        return CheckResult("failed", f"{type(exc).__name__}: {exc}")

    def summary(name: str, p: ResolvedSandboxPolicy) -> str:
        egress = "ALL (open)" if p.allow_all_egress else (", ".join(p.egress_allow) or "none")
        ports = ", ".join(str(x) for x in p.loopback_ports) or "none"
        return f"{name}: egress+[{egress}] loopback[{ports}]"

    detail = (
        f"{summary('plan', plan)}; {summary('implement', impl)}; "
        f"proxy_worker_threads[{impl.proxy_worker_threads}]"
    )
    if plan.allow_all_egress or impl.allow_all_egress:
        return CheckResult(
            "ready",
            f"WARNING: allow_all_egress is ON — egress is open (tight default disabled). {detail}",
        )
    return CheckResult("ready", detail)


def _observability(settings: Settings) -> CheckResult:
    obs = settings.observability
    if not obs.enabled:
        return CheckResult("skipped", "observability.enabled is false")
    return CheckResult(
        "ready",
        f"Phoenix traces at {settings.phoenix_endpoint} (project {obs.project_name})",
    )


def _tasks_extension() -> CheckResult:
    """The SEP-2663 tasks extension lets a capable client run centaur_plan in the background.

    Not fatal: clients without the tasks capability still run the tool synchronously, but then a
    long plan can exceed the client's request timeout.
    """
    try:
        import fastmcp_tasks  # noqa: F401
    except ImportError:
        return CheckResult("failed", "fastmcp-tasks is not installed; background tasks unavailable")
    return CheckResult(
        "ready",
        "tasks extension available; set protocolVersion=auto on the client entry to use it",
    )


def _executable(name: str) -> CheckResult:
    path = shutil.which(name)
    return (
        CheckResult("ready", path) if path else CheckResult("failed", f"{name} not found on PATH")
    )


def _identities(settings: Settings) -> CheckResult:
    """Each identity profile, the fields it sets, its token command and ssh_key file.

    The token command runs (as for a gh call) but only whether it yields a token is reported;
    neither the token nor the key path is printed.
    """
    profiles = settings.identities
    if not profiles:
        return CheckResult("skipped", "no [identities] profiles (host gh, ssh and git identity)")
    failed = False
    segments: list[str] = []
    for key, profile in profiles.items():
        parts = [f"{key}: sets {', '.join(profile.set_fields())}"]
        if profile.gh_token_command is not None:
            label = f'identity "{key}" gh_token_command'
            try:
                run_secret_command(profile.gh_token_command, label=label)
            except ConfigError as exc:
                failed = True
                parts.append(f"token {exc}")
            else:
                parts.append("token ok")
        if profile.ssh_key is not None:
            if Path(profile.ssh_key).expanduser().is_file():
                parts.append("ssh_key exists")
            else:
                failed = True
                parts.append("ssh_key missing")
        segments.append("; ".join(parts))
    return CheckResult("failed" if failed else "ready", " | ".join(segments))


def _build_credentials(settings: Settings) -> CheckResult:
    """The proxy credential routes the host build configs would yield, never their values.

    Parses every located host config (npm, pip, Maven) and the ``[buildenv]`` index URLs against
    the ``implement`` egress policy: each kept route is listed as ``ecosystem host path (kind)``
    and each host outside the allow-list as dropped. Names the worktree markers that gate each
    ecosystem. Report unsupported credentials without their values. Skip the check when
    no host config yields a route.
    """
    try:
        policy = settings.sandbox.resolve("implement")
    except ValueError as exc:
        return CheckResult("failed", f"{type(exc).__name__}: {exc}")
    try:
        routes = host_credential_routes(settings, frozenset(eco for eco, _ in _ECOSYSTEM_MARKERS))
    except BuildEnvError as exc:
        return CheckResult("failed", str(exc))
    gating = "; ".join(f"{eco} with {', '.join(markers)}" for eco, markers in _ECOSYSTEM_MARKERS)
    if not routes:
        return CheckResult("skipped", f"no host build credentials (routes gate on: {gating})")
    try:
        derived = settings.model_hosts
    except (KeyError, ValueError):  # an invalid model config is reported by the model checks
        derived = ()
    try:
        kept = routes_for(routes, policy, derived)
    except BuildEnvError as exc:
        return CheckResult("failed", str(exc))
    lines = [f"{r.ecosystem} {r.host}{r.path_prefix or '/'} ({r.kind})" for r in kept]
    lines += [
        f"{r.ecosystem} {r.host}{r.path_prefix or '/'} dropped: not in egress allow-list"
        for r in routes
        if r not in kept
    ]
    return CheckResult("ready", f"{'; '.join(lines)} | routes gate on: {gating}")


def _llm_backend(settings: Settings) -> CheckResult:
    """Report the backend: native, or the gateway's ``[llm.gateway].base_url``."""
    try:
        settings.validate_backend()
    except ConfigError as exc:
        return CheckResult("failed", str(exc))
    if settings.llm.backend == "gateway":
        return CheckResult("ready", f"gateway at {settings.gateway_url}")
    return CheckResult("ready", "native: providers called directly")


def _model_api_key(settings: Settings) -> CheckResult:
    """Resolve each distinct in-use provider's key (never shows the value).

    Each provider resolves on its own: its ``api_key_command`` when set, else its env var.
    """
    try:
        settings.validate_models()
    except ConfigError:
        return CheckResult("skipped", "needs a valid model configuration (see the model checks)")
    found: list[str] = []
    missing: list[str] = []
    for provider in settings.model_providers():
        source = settings.model_key_source(provider)
        try:
            settings.model_api_key(provider)
        except ConfigError as exc:
            if settings.llm.key_command(provider) is None:
                missing.append(f"{provider}: missing {source}")
            else:
                missing.append(f"{provider}: {exc}")
        else:
            found.append(f"{provider}: from {source}")
    if missing:
        return CheckResult("failed", "; ".join([*missing, *found]))
    return CheckResult("ready", "; ".join(found))


def _agent_models(settings: Settings) -> dict[str, CheckResult]:
    """Report each agent's resolved model as ``<id> -> <provider> via <backend>`` (offline).

    A model id whose form doesn't match the backend fails every key with the validation message.
    Several agents can share one report key (the implement coder stages all use ``impl_model``);
    the first agent's line is kept.
    """
    try:
        settings.validate_models()
    except ConfigError as exc:
        failed = CheckResult("failed", str(exc))
        return {key: failed for key, _agent in _AGENT_MODEL_CHECKS}
    backend = settings.llm.backend
    results: dict[str, CheckResult] = {}
    for key, agent in _AGENT_MODEL_CHECKS:
        if key in results:
            continue
        model = settings.agent_model(agent)
        results[key] = CheckResult(
            "ready", f"{model} -> {model_provider(backend, model)} via {backend}"
        )
    return results


async def _probe_request(model: Model, settings: ModelSettings) -> None:
    """Send one tiny sentinel request (the seam tests replace)."""
    await model_request(
        model, [ModelRequest.user_text_prompt(_SENTINEL_PROMPT)], model_settings=settings
    )


def _sentinel_settings(cfg: ModelTurnConfig) -> ModelSettings:
    """``model_settings(cfg)`` plus a timeout and, for a Claude id, ``max_tokens`` at its cap.

    The output cap always exceeds the Anthropic thinking budget, so a valid effort is never
    rejected for ``max_tokens <= budget``.
    """
    settings = model_settings(cfg)
    settings["timeout"] = _SENTINEL_TIMEOUT_SECONDS
    if "max_tokens" not in settings:
        bare = cfg.model_id.removeprefix("anthropic:")
        if (cfg.backend == "gateway" or bare != cfg.model_id) and (
            cap := _claude_max_output_tokens(bare)
        ) is not None:
            settings["max_tokens"] = cap
    return settings


def _describe_error(exc: Exception) -> str:
    if isinstance(exc, ModelHTTPError):
        return f"{type(exc).__name__}: HTTP {exc.status_code}"
    return f"{type(exc).__name__}: {exc}"


async def _reasoning(settings: Settings, check_reasoning: bool) -> CheckResult:
    """The opt-in sentinel: baseline then reasoning-effort request per distinct (model, effort).

    Pairs whose effort is unset or ``none`` are skipped (they run on the model's default).
    """
    if not check_reasoning:
        return CheckResult(
            "skipped",
            "reasoning check not requested (pass check_reasoning=true; makes live model calls)",
        )
    try:
        settings.validate_models()
    except ConfigError:
        return CheckResult("skipped", "needs a valid model configuration (see the model checks)")
    pairs: dict[tuple[str, ReasoningEffort], AgentName] = {}
    for agent in _AGENT_TABLES:
        effort = settings.effective_reasoning(agent)
        if effort is not None and effort != "none":
            pairs.setdefault((settings.agent_model(agent), effort), agent)
    if not pairs:
        return CheckResult("skipped", "no agent sets a reasoning effort")
    lines: list[str] = []
    failed = False
    for (model_id, effort), agent in pairs.items():
        try:
            turn = settings.model_turn(agent)
        except ConfigError as exc:
            failed = True
            lines.append(f"{model_id}: {exc}")
            continue
        cfg = ModelTurnConfig.model_validate(turn.descriptor)
        model = build_model(cfg, api_key=turn.api_key, base_url=turn.base_url)
        try:
            await _probe_request(
                model, _sentinel_settings(cfg.model_copy(update={"thinking": None}))
            )
        except Exception as exc:  # noqa: BLE001 - any failure is reportable, never fatal here
            failed = True
            lines.append(
                f"{model_id}: baseline request failed ({_describe_error(exc)}) "
                "— not a reasoning problem"
            )
            continue
        try:
            await _probe_request(model, _sentinel_settings(cfg))
        except ModelHTTPError as exc:
            failed = True
            if 400 <= exc.status_code < 500:
                lines.append(
                    f"model {model_id} does not accept reasoning effort {effort} "
                    f"(HTTP {exc.status_code})"
                )
            else:
                lines.append(
                    f"{model_id} effort {effort}: thinking request failed ({_describe_error(exc)})"
                )
        except Exception as exc:  # noqa: BLE001 - any failure is reportable, never fatal here
            failed = True
            lines.append(
                f"{model_id} effort {effort}: thinking request failed ({type(exc).__name__})"
            )
        else:
            lines.append(f"{model_id} @ {effort}: ok")
    return CheckResult("failed" if failed else "ready", "; ".join(lines))
