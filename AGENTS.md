# AGENTS.md

How to work in this repo. `README.md` covers what centaur does and how to use it.

## Setup and checks

- Python 3.12, managed with `uv`. Never run bare `python` or `pip`; use `uv run ...`.
- `make sync` installs dependencies. `make format` formats.
- `make check` is the gate: ruff lint, mypy strict, pytest and the format check. Run it before
  declaring work done; all four must pass.
- One test: `uv run pytest tests/test_plans.py::test_name -q`.

## Layout

```
src/centaur/
  cli.py, server.py     the CLI and the MCP server
  tools/                one module per MCP tool, plus the @trace and @requires decorators
  workflows/            parent-side flows: plan, implement, verify, land, reflect
  agents/               pydantic-ai agents; each turn runs inside the sandbox
  sandbox/              the nono turn runner and the parent-side build env
  sandbox/host/         host detection: OS and toolchain providers -> one HostProfile
  config.py             the config file, models, budgets and sandbox policy
  state.py, toollog.py  the two SQLite databases (state.db, toollog.db)
  workspace.py          git mirror, work sessions, commit, push and PR
tests/                  one test_<module>.py per module
```

## Conventions

- ruff (line length 100) and mypy strict. `ruff format` does not wrap comments or docstrings; wrap
  them by hand.
- `from __future__ import annotations` in every module, and full type annotations.
- MCP tool parameters use `Annotated[T, Field(description=...)]`. The descriptions are the
  client-facing API; keep them accurate.
- Comments and docstrings describe the current behaviour, never its history. Update them, and
  `README.md`, in the same change as the behaviour.
- Every behaviour change updates the matching test file. Tests never touch the network.
- Test behaviour, not prose: no test asserts on the wording of a doc or docstring, or that a
  removed symbol stays absent.
- No design docs in the repo. The rationale goes in the PR description and the commit message.

## Invariants

- **Parent and child.** Each agent turn runs in a nono sandbox (`sandbox/runner.py`). The child
  does no git, credential or database I/O. Data crosses only as scratch files named by
  `CENTAUR_TURN_*` env vars; to pass something new, add one rather than widening the sandbox.
  The child's `.git` in a work session is untrusted and never read by the parent; the child gets
  the parent-owned git dir read-only plus a private index copy (`GIT_INDEX_FILE` in scratch).
- **Host support.** Every OS- or package-manager-specific fact lives in `sandbox/host/`: one OS
  provider and any number of toolchain providers merge into a `HostProfile` the runner and build
  env read. No OS or package-manager conditionals anywhere else. Providers grant the narrowest real
  paths, never all of `/proc`, `$HOME`, `/tmp` or a package manager's mutable data, and never
  base a grant on anything an agent produced.
- **Egress.** A turn reaches only its model provider and the allow-listed hosts. One
  `ResolvedSandboxPolicy` drives the runner caps, the agent's sandbox prompt and the turnlog; keep
  them in sync. There is no Docker in the sandbox.
- **Secrets.** The agent never handles a secret. Model keys are read only in the parent (env var
  or `api_key_command`) and reach the child only as `CENTAUR_MODEL_KEY`. Host build credentials
  (npm, pip, Maven) are read only in the parent and reach nono only as credential route files
  (parent-only, 0600, outside every sandbox grant, deleted once the proxy has read them at
  start); the proxy adds them to GET/HEAD requests on the registry path, so a turn can download
  through them but never sees them, publish and deploy cannot authenticate, and a header-echoing
  upstream would reflect them.
  Staged build configs carry no credential. Identity profiles (git/gh) stay separate. Never put a
  secret in the payload, the toollog or a config file.
- **One task, one repo, one PR.** The `task_id` is the branch name, checkout directory and lock
  name. Split work that spans repos or PRs into several tasks.
- **State.** `state.db` holds identity (manifest, requirements, plan, repo guide), `toollog.db` is
  the event history, and git is ground truth for artifacts. No fact lives in two places. Work-state
  is computed from the toollog (`manifest.project_for_task`); never store a stage.
- **Git.** Only `land` pushes. `base_sha` is never advanced: no rebase or merge. The parent makes
  every commit as the host operator, with no author override unless an identity profile sets
  `user_name`, `user_email` or `signing_key`. A work session's git dir is parent-owned
  (`<state>/gitdirs/<repo_key>/<task_id>`, read-only to turns), and every parent git call on a
  session goes through `workspace._session_repo_git` (explicit `--git-dir`/`--work-tree`); the
  worktree's `.git` is never read. Parent status ignores submodules and staging excludes every
  gitlink from the parent's own index and HEAD. Never give the child the operator's gitconfig or
  gpg-agent.
- **Plans** are typed `state.db` rows. The markdown is a view: never written to a file, never
  parsed back. Human review happens between tool calls, not inside one.
- **Telemetry.** Record metrics from the typed `pydantic-ai` run object where they are produced;
  never reconstruct them from Phoenix or OTel spans. `@trace` owns only the toollog row. New
  context goes in `attributes`, not new columns. Recording never fails a tool.
- **Tool preconditions** are declared with `@requires(...)`. No tool takes the session lock or opens
  a work session by hand.
- **Schema changes.** Additive columns are reconciled on open. Anything else bumps
  `SCHEMA_VERSION` and adds a `_MIGRATIONS` step; never delete and recreate a database for a bump.
- **Tool errors in a turn.** Only `ModelRetry` and `ToolFailed` reach the model. Use `ToolFailed`
  for a transient infrastructure failure (it does not consume `tool_retries`). Fix a retry storm
  with a guard capability, not a higher cap.
- **Budgets** live in `config.py` and reach the child through `Settings.turn_budget`. Children read
  them strictly, with no fallback.

## Before you finish

1. `make format`
2. `make check`
3. Update `README.md` and the relevant docstrings if behaviour or tool signatures changed.

## Releasing

1. Bump `version` in `pyproject.toml`, run `uv lock`, and merge the change to `main`.
2. Publish a GitHub release from `main` tagged `v<version>` (for example `v0.5.0`).

`.github/workflows/publish.yml` then runs CI, checks the tag matches the version, builds and
smoke-tests the wheel and sdist, and uploads them to PyPI through trusted publishing.
