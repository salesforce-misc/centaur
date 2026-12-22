# centaur

![centaur](assets/centaur.webp)

A local software factory that plans and builds a change against a target repo and opens the PR. It is a CLI whose `centaur mcp` subcommand serves the factory as a set of MCP tools.

## Why centaur

centaur is a software factory that runs on your machine, not a shared service you queue behind. It is **zero-infra**[^phoenix]: nothing to deploy, no central cluster to provision, no capacity to ration. The work runs where you already are. Add a user and you add their compute: the factory is distributed by nature, because every operator brings their own.

Because it is local, it is yours. Point it at different models, loosen or tighten the sandbox, move the budgets around. Bend it to how you actually work. Keep those changes to yourself, or contribute them back upstream. Your call.

[^phoenix]: The one exception is optional tracing, which exports to a local Arize Phoenix you run yourself (a single `docker run`). It is off by default and nothing else depends on it; the first-party toollog telemetry is infra-free.

```
  ┌──────┐  ┌───────────┐  ┌────────┐  ┌──────┐  ┌─────────┐
  │ plan │─▶│ implement │─▶│ verify │─▶│ land │─▶│ reflect │
  └──────┘  └───────────┘  └────────┘  └──────┘  └─────────┘
```

**plan → implement → verify → land** drafts a plan, builds it, checks its own work, and opens the PR. **reflect** reads an episode back out of the toollog, checks how its PR actually fared, and judges where the turns lost effort, so that can feed the next change. A factory that learns from what it ships, not just one that ships.

## Install

centaur is published on PyPI as [`centaur-factory`](https://pypi.org/project/centaur-factory/). It needs macOS or Linux (Debian/Ubuntu, RHEL/Fedora, or another distro on a generic profile), [`uv`](https://docs.astral.sh/uv/getting-started/installation/), `git`, and `gh` (run `gh auth login`).

```bash
uv tool install centaur-factory --python 3.12
uv tool update-shell   # once: puts ~/.local/bin on your PATH
```

To update, run `uv tool upgrade centaur-factory`, then restart your client.

## Configure

`centaur configure` writes `~/.config/centaur/config.toml` (or `$XDG_CONFIG_HOME/centaur/config.toml`).

### Native

```bash
centaur configure openrouter \
  --api-key-command "op read op://Private/openrouter/credential"
```

Anthropic and OpenAI are also native providers (`centaur configure anthropic`, `centaur configure openai`).

### Gateway

```bash
centaur configure gateway \
  --url https://llm-gateway.example.com/v1 \
  --api-key-command "op read op://Private/llm-gateway/credential"
```

### Key from an environment variable

```bash
export OPENROUTER_API_KEY="<your key>"
centaur configure openrouter
```

### Identity profiles

By default centaur acts as the host: gh uses an inherited `GH_TOKEN` or gh's active account, git
transport uses `~/.ssh/config`, and commits use your global gitconfig. To act as a different
GitHub identity per org, add optional profiles to `config.toml`, keyed `"<host>/<org>"` or
`"<host>"` (a host-wide default):

```toml
[identities."github.com/salesforce-misc"]
gh_token_command = "gh auth token --hostname github.com --user demianbrecht"
ssh_key = "~/.ssh/id_ed25519_public"   # or ssh_command = "ssh -F ~/.ssh/config.public"
user_name = "Demian Brecht"
user_email = "demianbrecht@gmail.com"
signing_key = "<keyid>"
```

- Each task uses one profile, resolved from its `target_repo` (or, for verify-by-PR without a
  manifest and for reflect, from the PR URL). An SSH alias such as `github-public` is resolved to
  its real hostname with `ssh -G`. Host and org match case-insensitively: `"<host>/<org>"` first,
  then `"<host>"`, then no profile. Local paths and `file://` remotes get no profile. A cross-fork
  PR uses the fork's (the `target_repo`'s) profile, also for gh calls against the parent.
- Every field is optional; an unset one keeps the default above.
  - `gh_token_command` runs in the parent for each gh call. Its output goes only into that gh
    process's environment as `GH_TOKEN` (github.com and `*.ghe.com`), or as `GH_ENTERPRISE_TOKEN`
    plus `GH_HOST` for other hosts.
  - `ssh_key` (`ssh -i <key> -o IdentitiesOnly=yes`) or `ssh_command` sets `GIT_SSH_COMMAND` for
    clone, fetch, ls-remote and push. Context repos resolve their own profile for this only.
  - `user_name`, `user_email` and `signing_key` are passed to the commit as `-c user.*`; your
    `gpg.format` and `commit.gpgsign` still apply.
- `centaur_preflight` lists each profile, the fields it sets, whether its token command yields a
  token and whether its `ssh_key` file exists.
- A task's PR URL and base repository must use the same GitHub host as the target repository.
  Centaur resolves SSH aliases before comparing hosts. The fork and parent may have different
  owners. An existing task with a cross-host base can be corrected by calling
  `centaur_manifest_create` again with a same-host base or `pr_base_repo="origin"`.
- If you supply `GH_ENTERPRISE_TOKEN` or `GITHUB_ENTERPRISE_TOKEN` in the environment, set
  `GH_HOST` to the server that owns it. Centaur only forwards these variables to that server.
  Host-specific `gh` logins and identity profiles with `gh_token_command` work independently.
  Centaur ignores `GH_REPO` when choosing the destination.
- HTTPS git credentials are not covered.

## Coding harness integration

**Claude Code:**

```bash
claude mcp add centaur -- centaur mcp
```

**pi:** `pi install npm:pi-mcp-adapter`, then add to `~/.pi/agent/mcp.json`:

```json
{
  "mcpServers": {
    "centaur": { "command": "centaur", "args": ["mcp"], "protocolVersion": "auto" }
  }
}
```

**Anything else:** run `centaur mcp` as a stdio MCP server.

Then ask your client to run `centaur_preflight`. It names anything that is missing.

## Working with centaur

centaur executes; your harness converses. centaur takes a `task_id` and a `context` string. Your client fetches the ticket, docs, and review comments, and passes centaur the distilled result.

Every task starts with a manifest: it binds the task to its one repo and base branch and records the requirements (description plus acceptance criteria, named `AC-1..AC-N`) that plan, implement and verify work against. The `task_id` is a caller-chosen handle used verbatim as the branch name and worktree directory, so it must be a safe branch/path token (letters, digits, `.`, `_`, `-`). Derive it from the source work item for correlation. Have your client pull the story and create it:

```text
"Grab the task details for <task-id> from <my planner> and then create a centaur manifest.
 It's for git@github.com:salesforce-misc/centaur.git against the main branch."
  → centaur_manifest_create(task_id="<task-id>",
                            target_repo="git@github.com:salesforce-misc/centaur.git",
                            target_branch="main",
                            description="...", acceptance_criteria=["...", "..."])
```

From there, every tool takes only the task id:

```text
"Plan it."
  → centaur_plan(task_id)                        # draft, returned as markdown
"Reuse TokenProvider instead of adding a client."
  → centaur_plan(task_id, context="...")         # revise
"Approve it and implement."
  → centaur_plan(task_id, approve=true)
  → centaur_implement(task_id)                   # commits locally
"Verify, then land."
  → centaur_verify(task_id)                      # checks against the acceptance criteria
  → centaur_land(task_id)                        # pushes and opens the PR
```

- **One task = one manifest = one repo = one PR.** Split a change into several tasks when it spans repos or several PRs: use `<task-id>` when one task covers the whole change, or `<task-id>-api` / `<task-id>-2` for each task of a split one. Reusing a task id reattaches to that task.
- **Iterate by steering:** feed verify findings or PR review comments back in with `centaur_implement(task_id, context="...")`.
- **Requirements changed?** Run `centaur_manifest_update`, then `centaur_plan(task_id, context="...")` to revise, then approve again.
- **Approval:** a draft also goes through an internal plan reviewer, and the plan is auto-approved when the reviewer signs off.

Centaur checks that a resumed session is still on its task branch. If you switched branches
or detached HEAD in the checkout, save any edits and return to the task branch before retrying.
`centaur_land` commits pending edits and pushes that exact commit. If the session changes during
the push or PR operation, centaur keeps the checkout and reports the pushed commit. Check the
remote and your local edits before retrying. The task ID is the push destination on the remote.
Use branch protection wherever you require changes to go through a PR.

Repository storage keys cannot be `.` or `..`. The configured state directory may be a symlink.
Keep the mirror, checkout and Git directory paths beneath it free of symlinks. Centaur checks
both session paths before abandoning a task, including tasks created by older versions.

The manifest mutation tools report what the call did in a `state` field: `centaur_manifest_create` returns `new` when it made the manifest and `revised` when it reattached to an existing one, `centaur_manifest_update` returns `revised`, and `centaur_manifest_abandon` returns `abandoned`.

## MCP tools

| Tool | What it does |
| --- | --- |
| `centaur_preflight(check_reasoning=False)` | Readiness check (config, model key, sandbox, `git`, `gh`, build credential routes). Run first. |
| `centaur_manifest_create(task_id, target_repo, target_branch="", pr_base_repo="", description="", acceptance_criteria=[])` | Binds a task to its one repo and records its requirements (`AC-1..AC-N`). `state` is `new` or `revised`. |
| `centaur_manifest_update(task_id, description="", acceptance_criteria=[], remove_acceptance_criteria=[])` | Amends the requirements. Follow with `centaur_plan` to revise. |
| `centaur_manifest_get(task_id)` / `centaur_manifest_list(repo_key="", state_filter="")` | Manifest plus computed work-state; `get` also returns the plan. |
| `centaur_manifest_abandon(task_id)` | Abandons a task for good and removes its local checkout. |
| `centaur_plan(task_id, context="", approve=False)` | Drafts, revises (`context`), or approves the plan. Local only; approval gates implement. |
| `centaur_implement(task_id, context="", rediscover=False)` | Builds the approved plan and commits locally. Never pushes. |
| `centaur_verify(task_id, context="", pr_url="")` | Runs the repo's own checks and judges the change against the AC. Informs, never gates. |
| `centaur_land(task_id)` | The only pusher: pushes the branch, opens or updates the PR (fork-aware). |
| `centaur_reflect(task_id, target_repo, fast=False)` | Read-only review of an episode: cost, lineage, PR outcome. `fast=False` adds an LLM judge. |

`target_repo` and a `pr_base_repo` override must be `ssh://[user@]host[:port]/path`, `user@host:path` (the host may be an SSH config alias), `https://host[:port]/path`, `file:///abs/path` or an absolute local path, with no part starting with `-`. Credentials in a URL are refused; use a credential helper or SSH. `target_branch` must be a valid branch name (`git check-ref-format --branch`) that does not start with `-`, and `pr_url` must be `https://<host>/<owner>/<repo>/pull/<number>`. git talks to remotes only over ssh, https and file.

## Supported toolchains

Centaur reuses selected host build settings and keeps a dependency cache per repository
(`<state>/__deps__/<repo_key>`, shared by that repo's tasks across runs). Older versions kept
one cache directly under `__deps__`. Those top-level cache directories can be deleted.

Centaur detects Homebrew (macOS or Linux), nvm, fnm, Volta, rustup, uv-managed Python and
the official Go distribution in `/usr/local/go`. These tools are available read-only.
`centaur_preflight` reports which were detected.

| Ecosystem | Host config reused | When |
| --- | --- | --- |
| Python (uv / pip) | `pip.conf` | `pyproject.toml`, `requirements*.txt`, `setup.py`, `setup.cfg` or `uv.lock` in the repo root |
| Node (npm / pnpm / yarn) | `.npmrc` | `package.json` in the repo root |
| Java (Maven / Gradle) | Maven mirrors, profiles and repositories from `~/.m2/settings.xml`, JDK selected from the root pom | root `pom.xml` |
| Rust (Cargo, via rustup) | none (lightly tested) |
| Go | No host Go configuration | Per-repository build and module caches on all build turns |

## Secure by default

Every agent turn runs in a kernel-enforced sandbox ([`nono`](https://pypi.org/project/nono-py/): Seatbelt on macOS, Landlock on Linux). It sees only its workspace and a scratch dir, and its network goes through an allow-list proxy that permits only your model provider. centaur makes every commit and push itself, on the host, as you.

A task's git history is centaur's, not the agent's. The session's git dir lives under `<state>/gitdirs/`, outside every sandbox write grant; implement and verify turns read it and get a private copy of the index, so they can inspect history (`status`, `diff`, `log`, `show`, `blame`) and roll files back (`git restore`, `git checkout -- <path>`) but cannot commit, stash, reset or switch branches. The worktree's `.git` is a pointer the agent can rewrite, so centaur never reads it: every git call it makes names the git dir explicitly. Nested repositories and submodules in the worktree are never descended into, so a config planted in one cannot run code on the host; a nested repository the base does not have is refused at commit. A checkout from before this layout (with a `.git` directory inside it) is refused: remove it, and the next run reconstructs it from the remote branch.

After each turn centaur kills the turn's process group; on Linux it also finds and kills processes that escaped the group (it is a child subreaper) once no turn is running. On macOS a process that calls `setsid` can outlive its turn and keep write access to the worktree and the repo's dependency cache until it is killed, and on Linux such a process lives until no turn is running. That is a gap in content integrity between turns (for example an edit after verify and before land), not a way to run code on the host.

To let a build reach a package index, allow its hosts:

```toml
[sandbox.implement]
egress_allow = ["pypi.org", "files.pythonhosted.org"]
```

Each runner starts its own nono proxy, and every turn is forked from the process that hosts
them. `proxy_worker_threads` (default 4, range 1..64) caps each proxy's tokio worker threads:
centaur sets `TOKIO_WORKER_THREADS` to it only while each proxy starts, overriding an exported
value without changing it. Lower it if proxy start or a turn's fork fails on a many-core host;
raise it only if a build turn's downloads are bound by the proxy.

```toml
[sandbox]
proxy_worker_threads = 4
```

Centaur reads host credentials in the parent. The proxy attaches them only to GET and HEAD
requests under the configured registry path on allowed hosts. Run `centaur_preflight` to
check the host, path, ecosystem and credential type without printing credentials.
The child uses a temporary local proxy token in the proxy URLs and Maven proxy entries.
Builds trust the proxy's CA through the CA bundle and a read-only JDK truststore.

### Private registries

Set the default registries in `config.toml` and allow their hosts for builds.

```toml
[buildenv]
npm_registry = "https://packages.example.com/repository/npm/"
go_proxy = "https://packages.example.com/repository/go/"

[sandbox.implement]
egress_allow = ["packages.example.com"]
```

- **npm** keeps default and scoped registry mappings. Use host-scoped `_authToken`, `_auth`
  or `username` with `_password`. HTTPS registry URLs can also supply Basic credentials,
  including `[buildenv].npm_registry`. Corepack uses that registry to fetch package managers
  such as pnpm and caches them per repository.
- **Go** uses `[buildenv].go_proxy` as its sole `GOPROXY` URL. Centaur adds no public or
  direct fallback. Omit it to keep Go's defaults. For modules missing checksums in `go.sum`,
  Go may need access to the checksum database through the mirror or a separate allowed host.
  On macOS, use Go 1.27 or newer for the proxy CA in `SSL_CERT_FILE`.
- **pip and uv** support HTTPS credentials in index URLs. Centaur handles both hyphens and
  underscores in pip option names. For authenticated `find-links`, use a directory URL ending
  in `/`. Set `PIP_CONFIG_FILE=/dev/null` to skip host pip settings.
- **Maven** matches plaintext server credentials to mirror and repository IDs. It also handles
  HTTPS credentials in repository URLs. Repositories and plugin repositories that share a
  destination use one route. Maven uses the turn's scratch directory for temporary files
  during checksum verification. The staged file keeps mirror and repository selection,
  profile activation, release and snapshot policies, and supported Java compiler and encoding
  properties. Other host profile properties are omitted.

If two tools share an allowed host, port and registry path, use the same credentials for both.
Preflight reports conflicting credentials before a build starts. Use literal registry URLs
without query strings or fragments. Use HTTPS for embedded credentials.
Keep one spelling of each pip option per section, since aliases count as the same option.
Centaur omits host proxy settings and inline client keys. If your build relies on custom settings,
verify dependency resolution with an empty cache before upgrading.

Known limits:

- A turn can still download through a routed credential; it just never sees it.
- Publishing and deploying from a turn cannot authenticate: writes get no credential.
- A registry that echoes request headers back would reflect the credential to the turn.
- On macOS pip needs `PIP_USE_DEPRECATED=legacy-certs` (set for build turns) until nono's minted certificates carry the serverAuth extended key usage.

## Client compatibility

`centaur_plan`, `centaur_implement`, `centaur_verify` and `centaur_reflect` take minutes, so they use the MCP tasks extension and run in the background on clients that support it.

- **Claude Code / FastMCP clients:** works as is.
- **pi:** needs `pi-mcp-adapter` with `"protocolVersion": "auto"` (see above).
- **Clients without tasks:** calls run synchronously; raise the client's tool timeout.

## Development

```bash
make sync
make check   # lint, types, tests, format: the gate CI runs
```

Real-sandbox smoke test for credential routes (outside pytest; needs network and a registry that requires auth): in a worktree with `package.json`, `pyproject.toml` and `pom.xml`, build the runner as `centaur_implement` does (`AgentTurnRunner(*settings.model_hosts, policy=settings.sandbox.resolve("implement"), credential_routes=prepare_build_credentials(settings, worktree, policy), build_state_dir=settings.state_dir)`), and run `centaur.sandbox._probe` with a `smoke` job whose commands are `npm view <pkg>`, `uv pip download <pkg>` (or `pip download <pkg>`) and `mvn dependency:get -Dartifact=<gav>`, on an `AgentTurn` from `prepare_build_env(settings, worktree, repo_key)`. Each command should succeed, and fail with 401 when run with `credential_routes=()`. Then grep the scratch dir, the turnlog and the probe output for the credential value: it must not appear.

The repo's `.mcp.json` (Claude) and `.pi/mcp.json` (pi) run your checkout via `uv run --project .`. The pi config sets `XDG_CONFIG_HOME`/`XDG_STATE_HOME` to `~/.centaur-dev`, so dev config and state stay separate from a release install; to write the dev config, prefix the configure command above with `XDG_CONFIG_HOME=$HOME/.centaur-dev/config uv run`. Contributor guidance lives in `AGENTS.md`.
