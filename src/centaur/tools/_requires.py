"""`@requires(...)`: declare the resources a tool needs; resolve them and inject them into its body.

A tool's prologue is declared, not hand-rolled: read the manifest, load the approved plan and the
requirements, take the task's session lock, open the work session. This decorator lists the
resources a tool REQUIRES as :class:`Resource` members. Before the body runs it RESOLVES each one
in the parent (raising a clear, actionable message when a precondition does not hold) and publishes
the values through a ``ContextVar``; the body reads them back with the typed accessors
(:func:`current_manifest`, :func:`current_plan`, :func:`current_requirements`,
:func:`current_session`), in the style of :func:`centaur.toollog.current_tool_call`. Injection
never touches the wrapped signature, so the FastMCP tool schemas are unchanged.

**Dependencies, order, single resolution, teardown.** A resource may depend on others
(``APPROVED_PLAN`` on ``MANIFEST``; ``WORK_SESSION`` on ``ACTIVE_MANIFEST`` and ``SESSION_LOCK``).
The decorator resolves the declared resources plus their transitive dependencies once each, in
enum order (dependencies always come first), on an ``AsyncExitStack`` that unwinds in reverse on
success, on a body error and on a failure part-way through resolution (so a failed session open
still releases the lock). Stacked ``@requires`` decorators share one scope: a resource already
resolved by an enclosing decorator is reused, never resolved again (so a stack never trips over
its own lock). An ``ACTIVE_MANIFEST`` (a manifest that is also not abandoned) satisfies a
``MANIFEST`` dependency, so ``implement``'s stack reads the manifest row once.

**Position expresses the recording tier.** ``@requires`` is a plain decorator: where you stack it
decides whether a failed precondition is recorded. Placed OUTSIDE ``@trace`` it runs BEFORE the
toollog scope opens, so a failure raises with no row (an identity precondition — you can't
meaningfully record a tool row for a non-existent task binding). Placed INSIDE ``@trace`` it runs
within the scope, so a failure records a ``status=error`` row (a workflow gate, or a busy session
lock, checked as part of the recorded run). ``implement`` uses both tiers:
:attr:`Resource.ACTIVE_MANIFEST` outside (no row) and :attr:`Resource.APPROVED_PLAN`,
:attr:`Resource.REQUIREMENTS` and :attr:`Resource.WORK_SESSION` inside (error row).

Two options cover verify and implement. ``pr_url_arg`` names a PR-url parameter: the manifest is
then resolved PR-aware (:func:`resolve_session_manifest`: a task with no manifest derives its repo
from the PR) and the work session is opened on the PR's base branch. ``pin_base`` opens the work
session on the manifest's pinned ``target_branch`` (implement); otherwise no base is passed.

There is no mirror resource: the repo mirror is an internal step of opening a checkout
(``open_work_session`` syncs it). Parent-only: resolvers read ``state.db``, take the flock and run
git in the unsandboxed parent; nothing here crosses the sandbox boundary or reaches a child.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import ParamSpec, TypeVar

from centaur import plans, requirements, state, workspace
from centaur.config import Settings
from centaur.plans import PlanContent
from centaur.requirements import Requirements
from centaur.tools._trace import resolve_load_settings

_log = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


class Resource(Enum):
    """A resource a tool requires, named with the work-session vocabulary.

    The member order is the fixed resolution order (every dependency precedes its dependant):

    * :attr:`MANIFEST` — the ``task_id -> repo`` binding in ``state.db`` (the manifest row).
    * :attr:`ACTIVE_MANIFEST` — that binding, refused if the task is abandoned (every tool that
      mutates or runs a task; abandon is terminal). Satisfies a ``MANIFEST`` dependency.
    * :attr:`APPROVED_PLAN` — the approved ``plan`` row's typed :class:`~centaur.plans.PlanContent`.
    * :attr:`REQUIREMENTS` — the ``requirements`` row, with AT LEAST ONE acceptance criterion (the
      AC are the authoritative rubric; a description-only row gives verify nothing to check).
    * :attr:`SESSION_LOCK` — the task's ``flock`` session lock (``LOCK_NB``), held for the whole
      body and released on exit.
    * :attr:`WORK_SESSION` — the reusable work-session checkout (``open_work_session``), opened
      only after the lock is held.
    """

    MANIFEST = "manifest"
    ACTIVE_MANIFEST = "active_manifest"
    APPROVED_PLAN = "approved_plan"
    REQUIREMENTS = "requirements"
    SESSION_LOCK = "session_lock"
    WORK_SESSION = "work_session"


# The uniform "no manifest" message, used wherever MANIFEST is required. A task is bound only
# at the creation point (centaur_manifest_create); a plan draft requires an existing one.
def _no_manifest_message(task_id: str) -> str:
    return f"no manifest for {task_id}; bind it to a repo with centaur_manifest_create first"


def require_manifest(settings: Settings, task_id: str) -> state.Manifest:
    """Assert the ``task_id -> repo`` binding exists; return it. Raises ``ValueError`` if absent.

    Validates the task id shape first (so a malformed id gets the precise format error, as the
    tools did inline), then reads ``state.db``. The returned row lets a validator that needs the
    derived ``repo_key`` (APPROVED_PLAN) avoid a second read.
    """
    task_id = plans.validate_task_id(task_id)
    manifest = state.get_manifest(settings.state_db, task_id)
    if manifest is None:
        raise ValueError(_no_manifest_message(task_id))
    return manifest


def require_active_manifest(settings: Settings, task_id: str) -> state.Manifest:
    """:func:`require_manifest`, then refuse an abandoned task with ``state.TaskAbandonedError``."""
    manifest = require_manifest(settings, task_id)
    if manifest.abandoned:
        raise state.TaskAbandonedError(manifest.task_id)
    return manifest


def load_approved_plan(settings: Settings, task_id: str) -> PlanContent:
    """Load the APPROVED typed plan from the ``state.db`` ``plan`` row, enforcing the approval gate.

    The single source of truth for "is there an approved plan for this task" — shared by the
    :attr:`Resource.APPROVED_PLAN` validator (which discards the content) and ``implement`` (which
    consumes it), so the gate and its messages never drift. The plan is the ``plan`` row keyed by
    ``task_id`` (the canonical store; there are no plan files). Approval is the human gate between
    "plan looks good" and "go build it", so a missing or unapproved plan is refused before any turn
    runs.
    """
    stored = state.get_plan(settings.state_db, task_id)
    if stored is None:
        raise ValueError(f"no plan for {task_id}; run centaur_plan (draft -> approve) first")
    if not stored.approved:
        raise ValueError(
            f"plan for {task_id} is not approved (status={stored.status!r}); run "
            f"centaur_plan(task_id=..., approve=true) before implementing it"
        )
    return stored.content


def require_requirements(settings: Settings, task_id: str) -> Requirements:
    """Assert a requirements row with at least one AC exists; return it. Else ``ValueError``.

    The single source of truth for the :attr:`Resource.REQUIREMENTS` gate, shared by the validator
    and the tools that load the row (plan / implement), so the gate and its message never drift.
    """
    row = state.get_requirements(settings.state_db, task_id)
    if row is None or not requirements.has_acceptance_criteria(row):
        problem = "no requirements" if row is None else "requirements with no acceptance criteria"
        raise ValueError(
            f"{problem} for {task_id}; record them with centaur_manifest_create(task_id=..., "
            "target_repo=..., description=..., acceptance_criteria=[...]) first, or "
            "amend an existing manifest's with centaur_manifest_update(task_id=..., "
            "acceptance_criteria=[...])"
        )
    return row


def resolve_session_manifest(settings: Settings, task_id: str, pr_url: str) -> state.Manifest:
    """The manifest a PR-aware run (verify) attaches to: the active row, else one derived from a PR.

    A task with a manifest gets :func:`require_active_manifest` (so an abandoned task is refused
    even when a ``pr_url`` is given). A task with no manifest and a ``pr_url`` gets an UNSAVED row
    whose repo is derived from the PR URL (``open_work_session`` persists it under the lock). With
    neither, it raises ``ValueError``.
    """
    task_id = plans.validate_task_id(task_id)
    if state.get_manifest(settings.state_db, task_id) is not None:
        return require_active_manifest(settings, task_id)
    if pr_url:
        return state.Manifest(task_id=task_id, target_repo=workspace.remote_from_pr_url(pr_url))
    raise ValueError(
        f"no manifest for {task_id}; bind it with centaur_manifest_create, "
        "or pass pr_url to verify a PR directly"
    )


@dataclass(frozen=True)
class _Call:
    """One decorated call's inputs to the resolvers."""

    settings: Settings
    task_id: str
    pr_url: str
    pr_aware: bool
    pin_base: bool


_Resolver = Callable[[_Call, Mapping[Resource, object]], AbstractAsyncContextManager[object]]


@dataclass(frozen=True)
class _Spec:
    deps: tuple[Resource, ...]
    resolve: _Resolver


@contextlib.asynccontextmanager
async def _manifest(call: _Call, _values: Mapping[Resource, object]) -> AsyncIterator[object]:
    yield require_manifest(call.settings, call.task_id)


@contextlib.asynccontextmanager
async def _active_manifest(
    call: _Call, _values: Mapping[Resource, object]
) -> AsyncIterator[object]:
    if call.pr_aware:
        yield resolve_session_manifest(call.settings, call.task_id, call.pr_url)
    else:
        yield require_active_manifest(call.settings, call.task_id)


@contextlib.asynccontextmanager
async def _approved_plan(call: _Call, values: Mapping[Resource, object]) -> AsyncIterator[object]:
    manifest = values[Resource.MANIFEST]
    assert isinstance(manifest, state.Manifest)
    yield load_approved_plan(call.settings, manifest.task_id)


@contextlib.asynccontextmanager
async def _requirements(call: _Call, _values: Mapping[Resource, object]) -> AsyncIterator[object]:
    yield require_requirements(call.settings, call.task_id)


@contextlib.asynccontextmanager
async def _session_lock(call: _Call, _values: Mapping[Resource, object]) -> AsyncIterator[object]:
    locks_dir = call.settings.state_dir / "locks"
    with workspace.session_lock(locks_dir, plans.validate_task_id(call.task_id)):
        yield None


@contextlib.asynccontextmanager
async def _work_session(call: _Call, values: Mapping[Resource, object]) -> AsyncIterator[object]:
    manifest = values[Resource.ACTIVE_MANIFEST]
    assert isinstance(manifest, state.Manifest)
    settings = call.settings
    locks_dir = settings.state_dir / "locks"
    base: str | None = None
    identity = await asyncio.to_thread(_session_identity, call, manifest)
    if call.pr_aware and call.pr_url:
        # Only the base is recovered from the PR: the branch is deterministic (the task id).
        ref = await asyncio.to_thread(
            workspace.pull_request_ref,
            manifest.target_repo,
            call.pr_url,
            repos_dir=settings.repos_dir,
            locks_dir=locks_dir,
            identity=identity,
        )
        base = ref.base_branch
    elif call.pin_base:
        base = manifest.target_branch or None
    # No teardown: the checkout persists across implement/verify/land; land removes it itself.
    yield await asyncio.to_thread(
        workspace.open_work_session,
        manifest.target_repo,
        manifest.task_id,
        repos_dir=settings.repos_dir,
        worktrees_dir=settings.worktrees_dir,
        gitdirs_dir=settings.gitdirs_dir,
        locks_dir=locks_dir,
        state_db=settings.state_db,
        base=base,
        identity=identity,
    )


def _session_identity(call: _Call, manifest: state.Manifest) -> workspace.Identity | None:
    """The task's one identity profile: from the PR URL for verify-by-PR on a task with no stored
    manifest, else from the manifest's ``target_repo``."""
    profiles = call.settings.identities
    if not profiles:
        return None
    stored = state.get_manifest(call.settings.state_db, manifest.task_id)
    if call.pr_aware and call.pr_url and stored is None:
        return workspace.pr_url_identity(profiles, call.pr_url)
    return workspace.resolve_identity(profiles, manifest.target_repo)


_SPECS: dict[Resource, _Spec] = {
    Resource.MANIFEST: _Spec((), _manifest),
    Resource.ACTIVE_MANIFEST: _Spec((), _active_manifest),
    Resource.APPROVED_PLAN: _Spec((Resource.MANIFEST,), _approved_plan),
    Resource.REQUIREMENTS: _Spec((), _requirements),
    Resource.SESSION_LOCK: _Spec((), _session_lock),
    Resource.WORK_SESSION: _Spec((Resource.ACTIVE_MANIFEST, Resource.SESSION_LOCK), _work_session),
}

_ORDER = {resource: index for index, resource in enumerate(Resource)}
assert all(_ORDER[d] < _ORDER[r] for r, spec in _SPECS.items() for d in spec.deps), (
    "a Resource dependency must precede its dependant in enum order"
)

# The one implication between resources: an active manifest IS the manifest row.
_SATISFIED_BY = {Resource.MANIFEST: Resource.ACTIVE_MANIFEST}

# The resources resolved by the enclosing @requires decorators of the current call.
_RESOLVED: ContextVar[Mapping[Resource, object]] = ContextVar(
    "centaur_requires_resolved", default=MappingProxyType({})
)


def _closure(declared: tuple[Resource, ...], scope: Mapping[Resource, object]) -> list[Resource]:
    """The declared resources plus their transitive deps, minus the scope's, in enum order."""
    needed: set[Resource] = set()
    pending = list(declared)
    while pending:
        resource = pending.pop()
        if resource not in needed:
            needed.add(resource)
            pending.extend(_SPECS[resource].deps)
    for resource, satisfier in _SATISFIED_BY.items():
        if satisfier in needed or satisfier in scope:
            needed.discard(resource)
    return sorted((r for r in needed if r not in scope), key=_ORDER.__getitem__)


def _resolved(resource: Resource) -> object:
    values = _RESOLVED.get()
    if resource not in values:
        raise RuntimeError(
            f"{resource.name} is not resolved here; declare @requires(Resource.{resource.name}) "
            "on the tool"
        )
    return values[resource]


def current_manifest() -> state.Manifest:
    """The manifest row resolved for MANIFEST or ACTIVE_MANIFEST."""
    value = _resolved(Resource.MANIFEST)
    assert isinstance(value, state.Manifest)
    return value


def current_plan() -> PlanContent:
    """The approved typed plan resolved for APPROVED_PLAN."""
    value = _resolved(Resource.APPROVED_PLAN)
    assert isinstance(value, PlanContent)
    return value


def current_requirements() -> Requirements:
    """The requirements row resolved for REQUIREMENTS."""
    value = _resolved(Resource.REQUIREMENTS)
    assert isinstance(value, Requirements)
    return value


def current_session() -> workspace.WorkSession:
    """The work session opened for WORK_SESSION."""
    value = _resolved(Resource.WORK_SESSION)
    assert isinstance(value, workspace.WorkSession)
    return value


def requires(
    *resources: Resource,
    task_id_arg: str = "task_id",
    pr_url_arg: str | None = None,
    pin_base: bool = False,
) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """Resolve ``resources`` (with their dependencies) and inject them into the wrapped async body.

    ``task_id_arg`` names the parameter carrying the task id (``"task_id"`` by default) — each
    resolver keys off it. ``pr_url_arg`` names a PR-url parameter (verify): the manifest is then
    resolved PR-aware and the work session opened on the PR's base; a non-empty PR url is checked
    with :func:`workspace.validate_pr_url` (``ValueError``) before any resource resolves.
    ``pin_base`` opens the work
    session on the manifest's ``target_branch`` (implement). Settings come from the wrapped tool's
    module ``load_settings`` (so a test that monkeypatches it steers the resolvers too). A
    settings-load failure (e.g. :class:`~centaur.config.MissingConfigError`) propagates and the
    body never runs: a tool must not run unchecked without a config.
    """

    def decorator(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            settings = resolve_load_settings(fn)()
            try:
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                arguments = dict(bound.arguments)
            except TypeError as exc:  # pragma: no cover - MCP binds by the public schema
                _log.debug("requires: could not bind arguments: %s", exc)
                arguments = {}
            pr_url = str(arguments.get(pr_url_arg) or "").strip() if pr_url_arg else ""
            if pr_url:
                # Before any resolver, so a malformed PR url never reaches gh or git.
                pr_url = workspace.validate_pr_url(pr_url)
            call = _Call(
                settings=settings,
                task_id=str(arguments.get(task_id_arg) or ""),
                pr_url=pr_url,
                pr_aware=pr_url_arg is not None,
                pin_base=pin_base,
            )
            scope = _RESOLVED.get()
            async with AsyncExitStack() as stack:
                values = dict(scope)
                for resource in _closure(resources, scope):
                    values[resource] = await stack.enter_async_context(
                        _SPECS[resource].resolve(call, values)
                    )
                    if resource is Resource.ACTIVE_MANIFEST:
                        values[Resource.MANIFEST] = values[resource]
                token = _RESOLVED.set(values)
                try:
                    return await fn(*args, **kwargs)
                finally:
                    _RESOLVED.reset(token)

        return wrapper

    return decorator
