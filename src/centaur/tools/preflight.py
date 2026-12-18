"""`centaur_preflight`: check configuration, credentials, models, and tooling before use."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from centaur.config import load_settings  # noqa: F401 - @trace resolves it from this module
from centaur.preflight import run_preflight
from centaur.toollog import current_tool_call
from centaur.tools._trace import trace


@trace("centaur_preflight", attributes=lambda _s, _a: {"mode": "preflight"})
async def centaur_preflight(
    check_reasoning: Annotated[
        bool,
        Field(
            description="Also send a tiny live baseline + reasoning-effort request per distinct "
            "(model, effort) pair, parent-side. Off by default (preflight stays offline)."
        ),
    ] = False,
) -> dict[str, object]:
    """Report server readiness.

    Validates the configuration file, which is required: with no file (or an invalid one) the
    report is not-ready with a ``config`` message naming the path and ``centaur configure``, and no
    file is written. Then reports the ``[llm].backend`` (native, or the ``[llm.gateway].base_url``;
    ``llm_backend``), that every agent model (plan, review, impl, impl_review, verify, judge)
    matches the ``[llm].backend`` id form (reported offline as ``<id> -> <provider> via
    <backend>``), that each in-use provider's key resolves from its own ``api_key_command`` or env
    var, and that the sandbox, ``git``, and ``gh`` are available. ``build_credentials`` lists each
    proxy credential route the host build configs would yield (host, path prefix, ecosystem,
    credential kind, never the value), the hosts dropped for lying outside the implement egress
    allow-list, and the worktree markers that gate each ecosystem. All of that is offline; with
    ``check_reasoning`` it also runs the live, parent-side reasoning-effort sentinel (a baseline
    then an effort request per distinct (model, effort) pair), otherwise ``reasoning`` is skipped.

    ``@trace`` records one ``toollog`` row (its ``result`` is the full report) — a parent-only tool
    runs no agent turn, so it writes no ``turnlog`` rows. The body sets the row's ``status`` from
    ``ready`` and annotates only a concise failed-check summary (the detailed ``checks`` live in
    ``result`` and are not duplicated). If config itself cannot load there is nowhere to record, so
    ``@trace`` runs the body unrecorded and the report is returned without a row.
    """
    report = await run_preflight(check_reasoning=check_reasoning)
    call = current_tool_call()
    if call is not None:
        call.status = "ok" if report.get("ready") else "error"
        if call.status == "error":
            # Name the failed checks as the error, so a glance at the row explains an unready run.
            # The full checks subtree is NOT copied here: it already lives in result, and the
            # attributes table is not retention-managed, so duplicating it would bloat it and risk
            # the two copies drifting.
            checks = report.get("checks")
            failed = (
                [
                    name
                    for name, c in checks.items()
                    if isinstance(c, dict) and c.get("status") == "failed"
                ]
                if isinstance(checks, dict)
                else []
            )
            call.attributes["error"] = f"not ready: {', '.join(failed)}" if failed else "not ready"
    return report
