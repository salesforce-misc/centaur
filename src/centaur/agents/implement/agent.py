"""The implement agents, composed from pydantic-ai-harness capabilities.

All run *inside* the nono sandbox (child processes). The plan is already typed (an approved
``PlanContent`` from ``centaur_plan``), so there is no compose turn — the agents consume the plan
directly. Four agent shapes:

* **discover** — a ``Coder`` turn over a WRITABLE checkout that maps the repo's build/test/CI entry
  points (verifying the key ones by running them) and returns a terse :class:`RepoGuide`. It has two
  modes: a FULL discover+warm (``build_discoverer``) that explores the repo AND warms the worktree,
  and a WARMUP-ONLY turn (``build_warmer``) used when the parent injects a cached guide: that one
  only warms the cold worktree from the known guide (runs its setup, confirms the primary check
  starts) and echoes the guide back, WITHOUT re-exploring. Both return a :class:`RepoGuide`.
* **write_tests** — a ``Coder`` turn that writes the FAILING tests first (TDD), returning a
  :class:`WriteTestsResult`.
* **implement** — a ``Coder`` turn over the writable checkout that writes the change and runs the
  relevant discovered check(s), returning an :class:`ImplementResult`.
* **review** — a read-only turn that judges the change against the plan, returning a
  :class:`ReviewResult`. Armed with read-only file tools plus a shell: the session checkout is an
  isolated clone with its own object store, so the reviewer works out the change itself with git
  against the session's pinned ``base_sha`` (``git status``, ``git diff <base_sha>``, blame/log).

``Coder`` bundles the file tools, an unrestricted ``shell`` (so the agent runs tests/installs), and
``RepoContext``. The writable coder turns (write_tests/implement) also carry the harness
``Planning`` capability so the agent keeps a live task list in front of itself across the turn.
Budgets/loop/guard come from the shared ``AgentParams.budget_capabilities``. The discoverer
additionally gets the read-only ``context_*`` toolset when context-repo clones are mounted (as the
planner does).

Every builder lays its system prompt out via :mod:`centaur.agents.prompting`: ``<role>``, the staff
sections for its nature (``core`` for discover/warmup, the authoring voice for
write_tests/implement, review lenses for review), the agent body, the ``<testing>`` policy for the
turns that write or judge tests (write_tests/implement/review), the ``<budget>`` section, then the
``pinned`` run-stable sections the child supplies. The user prompt carries only ``<instructions>`` +
``<steering>``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic_ai import Agent, PromptedOutput
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import (
    Coder,
    FileSystem,
    Planning,
    RepoContext,
    Shell,
)

from centaur.agents.context import record_context_usage
from centaur.agents.context_repos import context_repo_toolset
from centaur.agents.implement.types import (
    ImplementResult,
    RepoGuide,
    ReviewResult,
    WriteTestsResult,
)
from centaur.agents.planner.agent import AgentParams
from centaur.agents.prompting import StaffKind, system_base, testing_section

_OutputT = Any  # one of the implement types, per builder


# Git identity in the coder HOME's ``.gitconfig``. The parent owns every commit (implement's
# finalize) and the session git dir is read-only to the turn, so the identity only labels commits a
# repo's own tests make in their own scratch repos, rather than an identity git guesses from the
# hostname. A config FILE, not ``GIT_AUTHOR_*`` env: a repo's own tests that set an identity
# (``GIT_CONFIG_GLOBAL``, ``-c user.email``) still win, as on a dev box.
SANDBOX_GIT_NAME = "centaur-sandbox"
SANDBOX_GIT_EMAIL = "sandbox@centaur.invalid"
_SANDBOX_GITCONFIG = f"[user]\n\tname = {SANDBOX_GIT_NAME}\n\temail = {SANDBOX_GIT_EMAIL}\n"


def _coder_shell_env(shell_env: dict[str, str]) -> dict[str, str]:
    """Environment for the coder's bundled ``Shell`` commands (``uv sync``, ``pip``, ``git``, test).

    The harness ``Coder`` runs shell commands with only the workspace's inherited
    ``PATH``/``HOME``/locale; everything else a build needs must be forwarded explicitly. Rather
    than re-derive it here (and risk drifting from what the sandbox set on the process), we take the
    parent-resolved ``shell_safe`` set verbatim — the SINGLE source
    (``buildenv.resolve_shell_env``), handed across the boundary in the turn payload under
    ``_shell_env``. It is secret-free BY CONSTRUCTION (the proxy token and model key
    live in the separate ``confined`` set the shell path never sees), so there is no allow-list to
    maintain, no way to leak a secret.

    ``shell_env`` carries the sandbox proxy routing vars, ``TMPDIR`` (the scratch dir), the CA
    bundle (``SSL_CERT_FILE``/``REQUESTS_CA_BUNDLE``), and the host profile's env (e.g.
    ``DEVELOPER_DIR``). On top of it this adds the bits the Coder layer owns: a **writable HOME +
    XDG dirs**, so git config and uv/pip caches land somewhere permitted instead of the unwritable
    ``/var/empty``.

    HOME lives under ``$TMPDIR`` (the sandbox scratch dir — the one always-writable path), NOT under
    the worktree: a home in the worktree would be swept into ``git add -A`` by finalize (and
    committed/pushed), polluting the PR with caches and downloaded interpreters. Scratch is outside
    the repo and discarded when the turn ends.

    The HOME also gets a ``.gitconfig`` naming the sandbox identity (:data:`SANDBOX_GIT_NAME` /
    :data:`SANDBOX_GIT_EMAIL`): any commit made in the sandbox (a repo's tests creating their own
    repos) is clearly not the operator's, instead of carrying an identity git guesses from the
    hostname. The session's own history is the parent's: its git dir is read-only to the turn,
    and ``GIT_INDEX_FILE`` (in ``shell_env``) points git at the turn's private index copy.
    """
    env = dict(shell_env)
    scratch = Path(env.get("TMPDIR") or os.environ.get("TMPDIR", "/tmp"))
    home = scratch / "coder-home"
    for sub in (home, home / ".cache", home / ".local" / "share", home / ".config"):
        try:
            sub.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # best-effort; tools create their own subdirs under HOME as needed
    env["HOME"] = str(home)
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env["XDG_DATA_HOME"] = str(home / ".local" / "share")
    env["XDG_CONFIG_HOME"] = str(home / ".config")
    try:
        (home / ".gitconfig").write_text(_SANDBOX_GITCONFIG, encoding="utf-8")
    except OSError:
        pass  # best-effort: without it git guesses an identity
    return env


# Appended to the harness Coder's default guidance, which is otherwise language-neutral except for a
# "Zen of Python" reference and Python-leaning phrasing. We cannot edit that vendored text (Coder's
# instructions= only appends), so we neutralize the lean here: the generalized principles apply, but
# idiomatic adherence is to THIS repo's language/ecosystem, not Python.
_CODER_LANGUAGE_NOTE = """\
This repository may be in any language or framework. The engineering principles above are general
(the "Zen of Python" reference is incidental): apply them idiomatically to this repo's actual
language and ecosystem — follow its conventions, tooling, and the style of the surrounding code —
not Python's specifically.
"""

_WRITE_TESTS_ROLE = """\
You are a staff engineer writing the automated tests for a change BEFORE it is implemented
(lightweight TDD), in the WRITABLE repository in your workspace. You return a structured summary of
the tests you wrote."""

_WRITE_TESTS_INSTRUCTIONS = """\
A DIFFERENT agent will implement the feature afterwards and must make your tests pass — so your
tests are the specification, not a rubber stamp. You have a shell.

The approved plan is pinned below as the `plan` section (its Tests section lists the behaviours to
cover), the authoritative requirements (description + acceptance criteria AC-1..AC-N) as the
`requirements` section, and the repo guide (discovered build/test entry points + conventions) as the
`repo_guide` section; the test command rides in <steering>. Write tests for the behaviours in the
plan's Tests section, matching the repo's existing test conventions and layout (follow the repo
guide; its AGENTS.md guidance is also loaded for you). The `testing` section governs: skip any
listed case that would not make a meaningful test (an absence check, an implementation detail) and
say why in notes. Returning no tests at all is acceptable when none are warranted.

Then run the test command and confirm your new tests FAIL because the feature is absent, not
because of an import, collection, or syntax error. Fix any such errors so the only reason they fail
is the missing behaviour.

If <steering> carries REVIEW FEEDBACK, the change is being re-worked: update or extend the tests to
reflect it, then re-confirm they fail for the right reason against the current (pre-fix) code.

Return:
- summary: a short paragraph on what you tested.
- test_files: the repo-relative test files you created or modified.
- tests_added: the names/ids of the tests you added, when determinable.
- tests_fail_as_expected: true ONLY if the new tests run and fail because the feature is absent.
- test_command: a command scoping to just your new tests, if narrower than the one you were given.
- notes: anything the implementer or a human should know (e.g. a case you could not express).

Do NOT implement the feature yourself. Write only tests (and any test-only fixtures/helpers they
need). If you cannot make a test fail cleanly, record that in tests_fail_as_expected=false and notes
and return anyway; do not block the change. If you wrote no tests, return empty test_files and
tests_added, tests_fail_as_expected=false, and the reason in summary.
"""

_DISCOVER_ROLE = """\
You are a staff engineer DISCOVERING how a repository is built, tested, and checked. You return a
terse quickstart (a "repo guide") that later agents — an implementer and a verifier — rely on to
orient and to run the right checks."""

_DISCOVER_INSTRUCTIONS = """\
The repo is WRITABLE in your workspace and you have a shell. It may be in ANY language or framework,
and may embed SEVERAL (e.g. a frontend and a backend in one repo); discover its real entry points
rather than assuming a single toolchain.

Work from the repo's OWN guidance first — its AGENTS.md / CLAUDE.md, README, CONTRIBUTING, and task
runners (Makefile/Justfile/npm scripts/etc.) — then confirm against its manifests, lockfiles, and
CI config (e.g. .github/workflows). If context repos are listed (read them with the `context_*`
tools), fold in any cross-repo conventions they establish (shared build/test standards). Enumerate
EVERY distinct entry point that could matter to a change here: unit vs. integration/functional
test suites, lint, typecheck, a compile/build step, and each embedded stack's own commands. For
each, record the globs it covers so a later agent can run only what a change touches.

VERIFY the KEY entry points by actually running them (at least the primary test + build), so the
commands you report are real, not guessed — but do NOT exhaustively build/install every stack; a
terse, trustworthy map beats a complete-but-unverified one. Prefer the project's own commands.

Return (keep every field TERSE — this guide is injected into later prompts, so it is pure context):
- summary: a few sentences orienting an agent (stacks present, layout, how to build/run).
- targets: the entry points — each with name, kind (test/integration/lint/typecheck/build), command,
  setup (prereqs for that target), paths (globs it covers; empty = whole repo), and notes.
- conventions: terse style/tooling conventions distilled from the repo's guidance (not a dump).
- notes: how you discovered this, or what you could not verify.

Proceed-soft: if you cannot verify any runnable check, return an empty `targets` with the reason in
`notes` rather than failing — a later agent does its best. Do not invent a command you did not run.
"""

_WARMUP_ROLE = """\
You are a staff engineer WARMING UP a freshly checked-out repository so a later implementer arrives
to a ready environment. You return the known repo guide, echoed back."""

_WARMUP_INSTRUCTIONS = """\
The repo guide is ALREADY KNOWN (it is pinned below as the `repo_guide` section), so you do NOT
explore or re-derive it. Your ONLY job is to prepare this (possibly cold) worktree: resolve
dependencies and confirm the toolchain is usable. The repo is WRITABLE in your workspace and you
have a shell.

From the known repo guide, run the setup commands for the primary target(s) (dependency installs,
any build step the checks need), then confirm the primary check/build STARTS, i.e. that its deps
resolve and it begins running, WITHOUT running the whole suite to completion. Keep it light: warm
the env, do not re-map the repo or run every target. Do NOT change any tracked source files.

Return the SAME repo guide you were given, unchanged except that you may update `notes` to record
what you warmed and whether the primary check started cleanly. Do not add, drop, or rewrite targets:
the guide is authoritative; you are only confirming the environment is ready for it.
"""

_IMPLEMENT_ROLE = """\
You are a staff engineer implementing a change in the WRITABLE repository in your workspace, then
running the repository's checks against it. You return a structured summary of the change."""

_IMPLEMENT_INSTRUCTIONS = """\
Work through the steps of the approved plan pinned below as the `plan` section. The change must
satisfy every acceptance criterion in the `requirements` section (AC-N, the authoritative definition
of done). The repo guide (discovered build/test entry points + conventions) is pinned as the
`repo_guide` section: use it to run the checks relevant to what you changed — prefer the target(s)
whose paths cover your edits over running everything. Run them after making changes and fix failures
until they pass (or you have exhausted your budget). If the environment appears cold (dependencies
are missing when a check fails), run the relevant target's `setup` commands from the repo guide
first, then re-run the check. Follow the repo guide's conventions (its AGENTS.md guidance is also
loaded for you).

If <steering> says TESTS HAVE ALREADY BEEN WRITTEN for this change (with the test files), they are
the specification: make them pass by changing the IMPLEMENTATION. Do NOT delete, skip, or weaken the
tests to go green — if a test looks genuinely wrong, say so in your notes rather than gutting it.

Otherwise, follow the `testing` section and the plan's Tests section: add tests only where the
change adds or changes behaviour. When the change removes behaviour, delete or update the existing
tests that covered it; do not add tests asserting the removal.

If <steering> carries REVIEW FEEDBACK, address every finding, then re-run the tests.

Git: the workspace is a real git checkout of its own, and the change is scoped against the base sha
in the `task` section. Its history is read-only to you. Inspect your work with `git status`,
`git diff <base_sha>`, `git log`, `git show` and `git blame` (`git log <base_sha>..HEAD` for
anything committed). Roll back files with `git restore <path>` or `git checkout -- <path>`. You
cannot commit, stash, reset or change branches (those fail); the harness commits for you. Never
push or edit remotes or git config.

Return:
- summary: a short paragraph on what you implemented.
- files_changed: the repo-relative paths you created or modified.
- tests_passed: whether the test command passed at the end.
- notes: anything the reviewer or a human should know (e.g. a criterion you could not meet).
"""

_REVIEW_ROLE = """\
You are a staff engineer reviewing a proposed change against its approved plan and the task's
requirements. You return a structured verdict with actionable findings."""

_REVIEW_INSTRUCTIONS = """\
The plan is pinned below as the `plan` section, the authoritative acceptance criteria (AC-1..AC-N)
as the `requirements` section, and the base sha the change is scoped against in the `task`
section; the implementer's summary rides in <steering>. The repo is a real git checkout in your
workspace (read-only for you); work out the change yourself with git in your shell:
- `git status --porcelain` — uncommitted and untracked files (most of the change is uncommitted).
- `git diff --stat <base_sha>` then `git diff <base_sha> -- <path>` — the working tree vs the base,
  per file. Untracked files do not appear in `git diff`; read them whole.
- `git log <base_sha>..HEAD` / `git diff <base_sha>...HEAD` — anything already committed.
- `git show`, `git blame` — history and context for a line.
Review EVERY file listed by `git status` and `git diff --stat <base_sha>`. Use the read-only file
tools (`read_file`, `list_directory`, `search_files`, `find_files`) for the surrounding code a hunk
does not show (the rest of a function, its callers, other usages). Never modify the checkout (its
history is read-only to you anyway: commit, stash, reset and branch changes fail).

Judge whether the change correctly and safely satisfies every acceptance criterion (AC-N). Look for:
criteria not met, bugs or regressions, missing tests, and clear style/convention violations. Be
specific and actionable. Read in LARGE chunks and do not re-fetch the same slice repeatedly.

If <steering> says tests were authored separately for this change, verify the implementation
actually satisfies them AND that they were not weakened, skipped, or deleted to pass. Treat a test
that was gutted to go green as a request_changes finding.

Judge tests by the `testing` section and the plan's Tests section. If the plan says tests are not
required, do not request new ones unless the change adds or changes behaviour the plan did not
anticipate.

Return:
- verdict: "approve" if the change is good to ship, else "request_changes".
- summary: a short paragraph on your assessment.
- findings: for request_changes, each with observation (what is wrong), suggestion (the concrete
  fix), and location (file/section) — these are sent back to the implementer. Empty when approved.
"""


def _build(
    *,
    output_type: type[Any],
    role: str,
    kind: StaffKind,
    instructions: str,
    pinned: Sequence[str] = (),
    params: AgentParams,
    capabilities: list[Any],
    toolsets: list[Any],
    testing: bool = False,
) -> Agent[None, Any]:
    p = params
    # System layout: <role>, the staff sections for `kind`, the agent body, the <testing> policy
    # (when `testing`: the voice follows `kind`), <budget>, then `pinned`.
    # Only the body goes through .format() (it may own a `{request_limit}` placeholder); `pinned`
    # (sandbox, task, requirements, plan, repo guide) are verbatim fenced sections — NOT
    # formatted, because they carry literal braces (YAML, code). Each is a separate instruction
    # entry, so the harness pins them in the system prompt and never compacts them away like a
    # user-prompt section.
    system = [
        *system_base(role, kind, instructions.format(request_limit=p.request_limit)),
        *([testing_section("reviewer" if kind == "reviewer" else "author")] if testing else []),
        p.budget_prompt(),
        *pinned,
    ]
    agent: Agent[None, Any] = Agent(
        p.model,
        # PromptedOutput: schema in the prompt, reply parsed + validated — no forced tool_choice, so
        # it works across every backend.
        output_type=PromptedOutput(output_type),
        instructions=system,
        name=output_type.__name__,
        capabilities=[
            *capabilities,
            *p.budget_capabilities(
                # Every turn built here is a long, tool-heavy Coder/Shell turn: the discover,
                # warmup, write_tests and implement coder stages (all via _coder_agent), plus the
                # reviewer (build_reviewer) and the verifier (verify.agent reuses _coder_agent). Let
                # a genuinely full history escalate to a summary rather than lose old tool results
                # outright. It is gated on the real token target, so short stages (e.g. warmup)
                # never actually trigger it. The planner path does NOT go through _build, so it
                # keeps the default summarize=False.
                summarize=True,
            ),
        ],
        toolsets=toolsets,
        retries=p.tool_retries,
        model_settings=p.settings,
    )
    agent.instrument = p.instrument if p.instrument is not None else False
    # Record ReportContextUsage readings onto the trace (no-op when tracing is off).
    record_context_usage(agent)
    return agent


def _coder_agent(
    *,
    output_type: type[Any],
    role: str,
    kind: StaffKind,
    instructions: str,
    pinned: Sequence[str] = (),
    worktree: Path,
    shell_env: dict[str, str],
    toolsets: Sequence[Any] = (),
    testing: bool = False,
    **model_kw: Any,
) -> Agent[None, Any]:
    """A writable ``Coder`` turn over ``worktree`` (file tools + shell + RepoContext + Planning).

    ``role``/``kind`` open the system prompt (``<role>`` + :func:`staff_sections`); ``pinned`` are
    the run-stable fenced sections (``<sandbox>``, ``<task>``, ``<requirements>``, ``<plan>``,
    ``<repo_guide>``) the child supplies, appended verbatim after the body. ``toolsets`` are extra
    toolsets (the discoverer's ``context_*`` tools). ``testing`` pins the ``<testing>`` policy (the
    turns that write tests). ``model_kw`` are the :class:`AgentParams` fields, packed once here.
    """
    params = AgentParams(**model_kw)
    caps: list[Any] = [
        # Writable (read_only defaults False). env= reaches the Coder's bundled Shell: the parent-
        # resolved shell_safe env (proxy routing + TMPDIR + CA + host env) + a writable HOME
        # (not /var/empty). See _coder_shell_env.
        LocalWorkspace(str(worktree), env=_coder_shell_env(shell_env)),
        # bundles file tools + unrestricted shell + RepoContext. Its default guidance is Python-
        # flavoured (it cites the "Zen of Python"); we append a language-agnostic correction since
        # the harness gives no way to replace that baked-in text (instructions= only appends).
        Coder(sub_agents=False, instructions=_CODER_LANGUAGE_NOTE),
        # A live task list kept in front of the model across the turn (seeded from the plan via the
        # prompt). In-memory per turn; the plan is the durable source, so no PlanStore is wired.
        Planning(),
    ]
    return _build(
        output_type=output_type,
        role=role,
        kind=kind,
        instructions=instructions,
        pinned=pinned,
        params=params,
        capabilities=caps,
        toolsets=list(toolsets),
        testing=testing,
    )


def build_discoverer(
    *, context_roots: Mapping[str, Path] | None = None, **kw: Any
) -> Agent[None, RepoGuide]:
    """A ``Coder`` turn that discovers the repo's build/test entry points + warms the worktree.

    The FULL mode: explore the repo, verify the key checks by running them (which also warms the
    writable worktree), and return a terse :class:`RepoGuide`. ``context_roots`` (repo name ->
    read-only context-repo clone) add the ``context_*`` tools.
    """
    context_toolset = context_repo_toolset(context_roots or {})
    return _coder_agent(
        output_type=RepoGuide,
        role=_DISCOVER_ROLE,
        kind="core",
        instructions=_DISCOVER_INSTRUCTIONS,
        toolsets=[context_toolset] if context_toolset is not None else [],
        **kw,
    )


def build_warmer(**kw: Any) -> Agent[None, RepoGuide]:
    """A ``Coder`` turn that WARMS a cold worktree from an already-known (injected) ``RepoGuide``.

    The warmup-only mode used on a repo-guide cache hit: the guide is pinned (a ``<repo_guide>``
    entry in ``pinned``) and the agent only runs its setup commands + confirms the primary check
    starts, echoing the guide back WITHOUT re-exploring. Same ``Coder`` turn +
    ``output_type=RepoGuide`` as the full discoverer, so the node's ``RepoGuide.model_validate`` is
    unchanged.
    """
    return _coder_agent(
        output_type=RepoGuide,
        role=_WARMUP_ROLE,
        kind="core",
        instructions=_WARMUP_INSTRUCTIONS,
        **kw,
    )


def build_test_author(**kw: Any) -> Agent[None, WriteTestsResult]:
    """A ``Coder`` turn that writes the FAILING tests (TDD), returning :class:`WriteTestsResult`.

    A different agent than :func:`build_implementer`, by design: the tests are an independent
    specification the feature must satisfy, not the implementer's own self-check.
    """
    return _coder_agent(
        output_type=WriteTestsResult,
        role=_WRITE_TESTS_ROLE,
        kind="author",
        instructions=_WRITE_TESTS_INSTRUCTIONS,
        testing=True,
        **kw,
    )


def build_implementer(**kw: Any) -> Agent[None, ImplementResult]:
    """A ``Coder`` turn that writes the change + runs tests, returning :class:`ImplementResult`."""
    return _coder_agent(
        output_type=ImplementResult,
        role=_IMPLEMENT_ROLE,
        kind="author",
        instructions=_IMPLEMENT_INSTRUCTIONS,
        testing=True,
        **kw,
    )


def build_reviewer(
    *,
    worktree: Path,
    shell_env: dict[str, str],
    pinned: Sequence[str] = (),
    **model_kw: Any,
) -> Agent[None, ReviewResult]:
    """Review the change against the plan. Read-only; no Planning.

    Armed with read-only file tools plus the harness ``Shell``: the session checkout is an isolated
    clone with its own object store, so the reviewer runs git itself against the pinned
    ``base_sha``. The workspace is NOT wrapped read-only (a read-only workspace refuses to run
    commands); the read-only guarantee is nono's — review runs with no write roots. The shell env is
    :func:`_coder_shell_env` plus ``GIT_OPTIONAL_LOCKS=0`` so ``git status`` on the read-only mount
    never tries to write ``.git/index.lock``. ``pinned`` are the run-stable fenced sections
    (sandbox, task, requirements, plan), appended after the review-lens system base;
    ``model_kw`` are the :class:`AgentParams` fields.
    """
    env = {**_coder_shell_env(shell_env), "GIT_OPTIONAL_LOCKS": "0"}
    capabilities: list[Any] = [
        LocalWorkspace(str(worktree), env=env),
        FileSystem(read_only=True),
        Shell(),
        RepoContext(walk_up="repo_root"),
    ]
    toolsets: list[Any] = []
    return _build(
        output_type=ReviewResult,
        role=_REVIEW_ROLE,
        kind="reviewer",
        instructions=_REVIEW_INSTRUCTIONS,
        pinned=pinned,
        params=AgentParams(**model_kw),
        capabilities=capabilities,
        toolsets=toolsets,
        testing=True,
    )
