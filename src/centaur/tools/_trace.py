"""`@trace`: declare the parent tool-call row's lifecycle once.

``@trace`` wraps the WHOLE tool body in a :func:`centaur.toollog.tool_call` scope: it threads
``settings.toollog_db`` + ``retention_days`` through, writes the ``pending`` row at entry, resolves
``ok``/``error`` at exit, and sets ``result``/``manifest_id``/``attributes``, so the
pending-at-entry / ok-or-error-at-exit lifecycle is declared in ONE place:

* it resolves ``load_settings`` from the WRAPPED tool's module globals (so a test that monkeypatches
  ``some_tool.load_settings`` still steers the scope), reads ``toollog_db`` + the retention window
  off it, and opens the scope around the whole body — so a failure in the body's fallible setup
  (plan load, session open, runner build) is still recorded as a ``status=error`` row;
* it derives the ``manifest_id`` column + base ``attributes`` from the tool's BOUND ARGUMENTS — a
  ``manifest_arg`` parameter (or a custom ``manifest_id`` extractor, as plan uses) becomes the
  column, and an ``attributes`` callable maps the args onto the row's blob. Facts resolved only
  DURING the run (a plan's ``target_branch``, land's ``base_sha``) are pushed by the workflow via
  :func:`centaur.toollog.current_tool_call`;
* it stores the tool's RETURN VALUE as the row's ``result``; ``status`` defaults to ``ok``
  (``error`` on an escaping exception), and a tool that needs a content-derived status
  (``preflight``) still sets it via ``current_tool_call()`` inside its body;
* if ``load_settings`` cannot resolve (no config), there is nowhere to record, so the tool runs
  UNRECORDED and its result is returned unchanged. This path exists so ``centaur_preflight`` can
  report a missing or invalid config as not-ready; every other tool fails there on its own
  ``load_settings`` call or its ``@requires`` gate (which lets the load failure propagate).

SCOPE LIMIT: ``@trace`` owns ONLY the parent ``toollog`` row. Phoenix/OTel spans are emitted by
the sandboxed CHILD over OTLP (:mod:`centaur.agents.tracing`) — the opposite side of the sandbox
boundary — and the turn path (``turnlog``/``messagelog``) is captured at the source from the child's
``metrics.json`` / ``all_messages_json`` and merged into a :class:`~centaur.toollog.TurnRecord`.
This decorator NEVER touches Phoenix or the turn path; auto-instrumenting turns would reintroduce
the "reconstruct from spans" anti-pattern AGENTS.md calls the expensive lesson. Parent-row-only.
"""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, ParamSpec, TypeVar, cast

from centaur import toollog
from centaur.config import Settings
from centaur.config import load_settings as _default_load_settings

_log = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")

# Maps a tool call's bound arguments (plus the loaded settings) onto the row's base ``attributes``.
AttributeDeriver = Callable[[Settings, dict[str, Any]], Mapping[str, Any]]
# Extracts the ``manifest_id`` (task) from the bound args, for tools that derive it rather than
# naming a ``manifest_arg`` (plan uses one).
ManifestDeriver = Callable[[Settings, dict[str, Any]], str | None]


def resolve_load_settings(fn: Callable[..., Any]) -> Callable[[], Settings]:
    """The ``load_settings`` from ``fn``'s own module globals, else the canonical one.

    Resolved from the WRAPPED function's module (``inspect.unwrap`` follows ``functools.wraps``), so
    a test that does ``monkeypatch.setattr(some_tool, "load_settings", ...)`` steers both ``@trace``
    and ``@requires`` — the same name the tool body itself calls. Falls back to the real loader when
    a module does not shadow it.
    """
    root = inspect.unwrap(fn)
    candidate = getattr(root, "__globals__", {}).get("load_settings")
    if callable(candidate):
        return cast("Callable[[], Settings]", candidate)
    return _default_load_settings


def _bind(sig: inspect.Signature, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """The call's arguments as a name -> value dict (defaults applied). ``{}`` if binding fails."""
    try:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except TypeError as exc:  # pragma: no cover - MCP binds by the public schema
        _log.debug("trace: could not bind arguments: %s", exc)
        return {}


def _identity(
    settings: Settings,
    arguments: dict[str, Any],
    manifest_arg: str | None,
    manifest_id: ManifestDeriver | None,
    attributes: AttributeDeriver | None,
) -> tuple[str | None, dict[str, Any]]:
    """Derive ``(manifest_id, attributes)`` from bound args. Best-effort: never raises."""
    task_id: str | None = None
    attrs: dict[str, Any] = {}
    try:
        if manifest_id is not None:
            task_id = manifest_id(settings, arguments) or None
        elif manifest_arg is not None:
            value = arguments.get(manifest_arg)
            task_id = value or None
            # Mirror the identity onto the row's attributes too, but only when set so a plan
            # revise/approve (no ``task_id`` arg) does not stamp an empty string.
            if value:
                attrs[manifest_arg] = value
        if attributes is not None:
            attrs.update(attributes(settings, arguments))
    except Exception as exc:  # noqa: BLE001 - telemetry attributes must never fail the tool
        _log.debug("trace: could not derive call attributes: %s", exc)
    return task_id, attrs


def trace(
    tool: str,
    *,
    manifest_arg: str | None = None,
    manifest_id: ManifestDeriver | None = None,
    attributes: AttributeDeriver | None = None,
) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """Wrap an async MCP tool so its parent ``toollog`` row is declared once (see the module docs).

    ``tool`` is the row's ``tool`` name. ``manifest_arg`` names the parameter whose value is the
    task (the ``manifest_id`` column); ``manifest_id`` is a custom extractor for tools whose
    task is not a plain parameter (use at most one). ``attributes`` optionally maps the bound
    args + loaded settings onto the row's base attributes. The scope wraps the WHOLE body, so any
    failure records an ``error`` row; the return value becomes the row's ``result``.
    """

    def decorator(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            settings_loader = resolve_load_settings(fn)
            try:
                settings = settings_loader()
            except Exception:  # noqa: BLE001 - no settings => nowhere to record; run the tool anyway
                # With no config there is no toollog DB to write to, so run the tool UNRECORDED
                # rather than fail it on telemetry setup.
                return await fn(*args, **kwargs)

            arguments = _bind(sig, args, kwargs)
            mid, attrs = _identity(settings, arguments, manifest_arg, manifest_id, attributes)

            async with toollog.tool_call(
                settings.toollog_db,
                tool,
                manifest_id=mid,
                attributes=attrs,
                retention_days=settings.toollog.message_retention_days,
            ) as call:
                result = await fn(*args, **kwargs)
                call.result = result
                return result

        return wrapper

    return decorator
