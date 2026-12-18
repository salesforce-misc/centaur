"""Git mirror and checkout management under the centaur state directory.

Each repository is cloned once into ``<state>/repos/<name>`` (the **mirror**) and kept current. The
mirror is the fetch-once cache and the land handoff point; only the unsandboxed parent ever touches
it. A per-repo file lock (``flock``) serialises the clone/update so concurrent tasks never race on
the same mirror.

Every checkout is a **local clone of the mirror with its own copied object store**
(``git clone --no-hardlinks``; never ``--shared``, alternates, or a linked worktree), so it is
self-contained inside its sandbox mount: a sandboxed child can run ordinary git there, and nothing
it does (``gc --prune``, ``branch -D``, ``reset --hard``) can reach another checkout or the mirror.
The clone's ``origin`` is the mirror path (unreadable inside the sandbox) with a push URL that
cannot work (:data:`PUSH_URL_SENTINEL`). Two kinds of checkout live here:

* **Ephemeral clones** at ``<state>/worktrees/<name>/<uuid>`` (:func:`create_worktree`): created
  fresh off the current base and removed when a run ends. Used for read-only grounding (detached,
  holding no branch), so every path is unique and concurrent runs never collide.
* **Work sessions** at ``<state>/worktrees/<repo>/<task_id>`` (:func:`open_work_session`): the
  persistent, reusable clone ``centaur_implement`` / ``centaur_verify`` / ``centaur_land`` share for
  one task (one task targets exactly one repo — see AGENTS.md). Reused across tool calls
  (committed + dirty state carried locally), reconstructed from the remote on a different machine,
  and removed only by ``land``. Its canonical identity + the fixed ``base_sha`` live in the durable
  ``state.db`` manifest (:mod:`centaur.state`); the local checkout is the dirty-state carrier. A
  non-blocking **session lock** (``flock``, ``LOCK_NB``, keyed ``<task_id>``) serialises the tools
  that share one session without touching cross-session parallelism. See the work-session guardrails
  in AGENTS.md.

**A work session's git dir is parent-owned.** It lives at ``<state>/gitdirs/<repo>/<task_id>``
(:func:`session_git_dir`), outside every sandbox write grant; implement and verify turns get it
read-only, plus a private copy of the index in their scratch dir (``GIT_INDEX_FILE``), so a turn
can inspect history and roll files back but cannot commit, stash, reset or change branches. The
worktree's ``.git`` is only a gitfile for the child's convenience: the child can rewrite or replace
it, so the parent never reads it. Every parent git call on a session goes through
:func:`_session_repo_git` (explicit ``--git-dir``/``--work-tree``, ``submodule.recurse=false``, on
top of :func:`_session_git`'s hooks + fsmonitor off and config-injecting env vars removed), and
whether a checkout is a session is decided from the parent-owned git dir alone (an older checkout
with an in-tree ``.git`` is refused). Host global/system config is left intact, so commits stay
authored and signed as the host unless the task's identity profile sets an author or signing key
(:class:`Identity`).

**Nested repos never run anything in the parent.** The worktree content stays child-controlled,
and a nested repo's config (``filter.<x>.clean``) would run when git descends into it. So status
passes ``--ignore-submodules=all``, :func:`commit_all` stages with a pathspec exclude for every
gitlink in the parent's own index and HEAD tree, and a gitlink the HEAD tree lacks is unstaged and
refused before commit. Only parent-owned state decides any of this, so no child process racing the
parent (one that outlived its turn) can change it.

**The land handoff** (:func:`push_session_branch`) fetches the task branch from the parent-owned
git dir into a private ``refs/centaur/sessions/<branch>`` ref of the mirror. The mirror pushes
the verified commit to ``origin/<branch>`` and removes the private ref. :func:`resolve_pr_target`
selects the origin or a same-host parent before the push. :func:`open_pull_request` opens the PR
with an explicit head, qualified as ``<owner>:<branch>`` for a fork.

**Identity profiles.** A task resolves at most one :class:`Identity` from its ``target_repo``
(:func:`resolve_identity`) or a PR URL (:func:`pr_url_identity`), and passes it explicitly to the
three chokepoints: :func:`_gh` (``GH_TOKEN`` from the profile's token command, per call),
:func:`_remote_git` (``GIT_SSH_COMMAND``) and :func:`commit_all` (``-c user.*``). All gh calls
scope inherited enterprise tokens to the host named by ``GH_HOST``, even without a profile.

**Remotes, branches and PR URLs are untrusted input.** :func:`validate_remote`,
:func:`validate_branch` and :func:`validate_pr_url` check them at the tool boundary and again at
every git sink, which passes them after ``--`` or as full refspecs so git never parses one as an
option; every git call that talks to a remote (:func:`_remote_git`) is limited to the ssh, https
and file transports.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from centaur import state
from centaur.config import IdentityProfile, run_secret_command
from centaur.plans import branch_name, validate_task_id
from centaur.state import Manifest

_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_log = logging.getLogger(__name__)


class GitError(RuntimeError):
    """A git command failed."""


class SessionBusyError(RuntimeError):
    """Another run already holds this work session's lock (fail-fast, non-blocking)."""


@dataclass(frozen=True)
class Worktree:
    """A checkout (an isolated clone) plus the mirror it was cloned from.

    ``mirror`` is the clone source and the land handoff target; the checkout at ``path`` has its own
    object store and never shares one with it. ``branch`` is the checked-out branch, or ``""`` for
    a detached grounding checkout. ``head_sha`` is the commit the checkout was created at — recorded
    in the plan so an implementation agent can reason over drift between it and a later HEAD.
    ``git_dir`` is a work session's parent-owned git dir (:func:`session_git_dir`), or ``None`` for
    a grounding clone (whose ``.git`` sits in the checkout).
    """

    repo: str
    mirror: Path
    path: Path
    branch: str
    head_sha: str = ""
    git_dir: Path | None = None


def repo_name(remote: str) -> str:
    """Stable directory name for a remote (``github.com/acme/foo`` -> ``acme__foo``).

    Handles ``scheme://host/org/repo``, ``host/org/repo``, and scp-style ``git@host:org/repo``.
    Uses the last two path segments (org and repo) joined by ``__``, or the single segment.
    This stays readable for old manifests. Validate the result before using it for storage.
    """
    trimmed = remote.strip().removesuffix(".git").rstrip("/")
    without_scheme = re.sub(r"^[a-z]+://", "", trimmed).replace(":", "/")
    parts = [segment for segment in without_scheme.split("/") if segment]
    tail = parts[-2:] if len(parts) >= 2 else parts
    safe = "__".join(_NAME.sub("_", segment).strip("_") for segment in tail).strip("_")
    return safe or "repo"


def _validate_repo_key(key: str, *, field: str = "repo_key") -> None:
    if not key or key in (".", "..") or _NAME.search(key):
        raise ValueError(f"{field} must identify a single safe repository directory")


def _storage_path(root: Path, repo_key: str, task_id: str | None = None) -> Path:
    """A mirror or checkout below its storage root, including for pre-existing manifests.

    The configured state directory may itself be a symlink. The storage root immediately
    below it and each subsequent component must stay in that directory.
    """
    _validate_repo_key(repo_key)
    path = root / repo_key
    if root.is_symlink() or path.is_symlink():
        raise GitError("refusing a symlink in the repository storage path")
    if task_id is not None:
        path /= validate_task_id(task_id)
        if path.is_symlink():
            raise GitError("refusing a symlink in the task storage path")
    return path


def _canonical_remote(remote: str) -> str:
    """A normalized identity for a git remote, so equivalent forms compare equal.

    Strips a trailing ``.git`` and ``/``, drops the ``scheme://``, and maps the scp-style
    ``git@host:org/repo`` to ``host/org/repo``, so ``https://github.com/acme/brain``,
    ``git@github.com:acme/brain.git`` and ``github.com/acme/brain`` all collapse to the same value
    while ``github.com/acme/brain`` and ``gitlab.com/acme/brain`` stay distinct. Used only to detect
    a mirror-directory collision between genuinely different remotes (see :func:`sync_mirror`).
    """
    trimmed = remote.strip().removesuffix(".git").rstrip("/")
    without_scheme = re.sub(r"^[a-z]+://", "", trimmed)
    without_user = re.sub(r"^[^@/]+@", "", without_scheme)
    return without_user.replace(":", "/")


_REMOTE_FORMS = (
    "ssh://[user@]host[:port]/path, user@host:path (host may be an SSH config alias), "
    "https://host[:port]/path (no credentials), file:///abs/path, or an absolute local path"
)
# A host, owner or repo name: never starting with '-', so git and gh cannot read it as an option.
_NAME_PART = r"[A-Za-z0-9._][A-Za-z0-9._-]*"
_HOST = re.compile(_NAME_PART)
_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*)://")
_TRANSPORT = re.compile(r"^[A-Za-z0-9+.-]+::")
_SCP = re.compile(r"^([^@/:\s]+)@([^@/:\s]+):(.+)$")
_PR_URL = re.compile(rf"^https://({_NAME_PART})/({_NAME_PART})/({_NAME_PART})/pull/([0-9]+)/?$")


def _has_unsafe_char(value: str) -> bool:
    """Whether ``value`` holds any whitespace or control character."""
    return any(char.isspace() or ord(char) < 0x20 or ord(char) == 0x7F for char in value)


def validate_remote(value: str, *, field: str = "remote") -> str:
    """Return the stripped ``value`` if it is a git remote centaur accepts; else ``ValueError``.

    Accepted: ``ssh://[user@]host[:port]/path``, scp-style ``user@host:path`` (the host may be an
    SSH config alias), ``https://host[:port]/path`` with no userinfo, ``file:///abs/path`` and an
    absolute local path. Rejected: an empty value, whitespace or control characters, a leading
    ``-`` in the value, user, host or any path segment (so git cannot parse it as an option), a
    ``<transport>::`` remote helper, any other scheme, a derived repository key of ``.`` or ``..``,
    and userinfo carrying a credential. The error names ``field`` and the rule broken but never
    echoes the value, so no token leaks into a log.
    """
    value = value.strip()

    def reject(reason: str) -> ValueError:
        return ValueError(f"{field} {reason}; expected {_REMOTE_FORMS}")

    if not value:
        raise ValueError(f"{field} is required")
    if _has_unsafe_char(value):
        raise reject("must not contain whitespace or control characters")
    if value.startswith("-"):
        raise reject("must not start with '-'")
    if _TRANSPORT.match(value):
        raise reject("must not use a '<transport>::' remote helper")
    scheme = _SCHEME.match(value)
    scp = _SCP.match(value)
    if scheme:
        name = scheme.group(1).lower()
        rest = value[scheme.end() :]
        if name == "file":
            if not rest.startswith("/"):
                raise reject("must name an absolute path after file://")
            path = rest
        elif name in ("ssh", "https"):
            authority, slash, path = rest.partition("/")
            userinfo, at, hostport = authority.rpartition("@")
            if at and (name == "https" or ":" in userinfo):
                raise reject("must not carry credentials (use a credential helper or SSH)")
            if at and (not userinfo or userinfo.startswith("-")):
                raise reject("has an invalid user")
            host, colon, port = hostport.partition(":")
            if not _HOST.fullmatch(host):
                raise reject("has an invalid host")
            if colon and not (port.isascii() and port.isdigit()):
                raise reject("has an invalid port")
            if not slash or not path.strip("/"):
                raise reject("must name a repository path")
        else:
            raise reject("uses an unsupported scheme")
    elif scp:
        user, host, path = scp.groups()
        if user.startswith("-") or not _HOST.fullmatch(host):
            raise reject("has an invalid user or host")
    elif value.startswith("/"):
        path = value
    else:
        raise reject("is not a supported remote form")
    if any(segment.startswith("-") for segment in path.split("/")):
        raise reject("must not have a path segment starting with '-'")
    _validate_repo_key(repo_name(value), field=field)
    return value


def validate_branch(value: str, *, field: str = "target_branch") -> str:
    """Return the stripped ``value`` if it is a safe branch name; else ``ValueError``.

    The error names ``field``. A leading ``-``, whitespace and control characters are refused
    before any subprocess runs; then ``git check-ref-format --branch`` must accept the name
    unchanged (so an ``@{-N}`` shorthand, which it expands, is refused too).
    """
    value = value.strip()
    if not value:
        raise ValueError(f"{field} is required")
    if _has_unsafe_char(value):
        raise ValueError(f"{field} must not contain whitespace or control characters")
    if value.startswith("-"):
        raise ValueError(f"{field} must not start with '-'")
    invalid = ValueError(f"{field} is not a valid branch name (git check-ref-format --branch)")
    try:
        normalized = _git("check-ref-format", "--branch", value)
    except GitError:
        raise invalid from None
    if normalized != value:
        raise invalid
    return value


def validate_pr_url(value: str) -> str:
    """Return the stripped ``value`` if it is ``https://<host>/<owner>/<repo>/pull/<number>``.

    Host, owner and repo must not start with ``-``; a port, userinfo or trailing path is refused.
    Raises ``ValueError`` naming ``pr_url`` (never echoing the value).
    """
    value = value.strip()
    if not _PR_URL.fullmatch(value):
        raise ValueError("pr_url must be https://<host>/<owner>/<repo>/pull/<number>")
    return value


def pr_url_host(pr_url: str) -> str:
    """The lowercase hostname in a validated pull request URL."""
    match = _PR_URL.fullmatch(validate_pr_url(pr_url))
    assert match is not None
    return match[1].lower()


def remote_from_pr_url(pr_url: str) -> str:
    """Derive the scp-style SSH clone URL from a PR URL (``.../owner/repo/pull/N``).

    Used by verify-by-PR when the task has no manifest yet: the PR URL is the only repo signal.
    Raises ``ValueError`` on a URL :func:`validate_pr_url` rejects.
    """
    match = _PR_URL.fullmatch(validate_pr_url(pr_url))
    assert match is not None
    host, owner, repo, _ = match.groups()
    return f"git@{host}:{owner}/{repo}.git"


@dataclass(frozen=True, repr=False)
class Identity:
    """The identity profile one task acts as: the matched ``key``, the real ``host`` and its fields.

    Resolved once per task (:func:`resolve_identity`, :func:`pr_url_identity`) and passed to the gh,
    remote-git and commit chokepoints. The repr shows only the key, so a logged session never shows
    a key path or command. Nothing here is cached: the token command runs per gh call.
    """

    key: str
    host: str
    profile: IdentityProfile

    def __repr__(self) -> str:
        return f"Identity({self.key})"

    def gh_env(self, env: dict[str, str]) -> dict[str, str]:
        """``env`` with the profile's gh token applied (unchanged without ``gh_token_command``).

        github.com and GitHub Enterprise Cloud (``*.ghe.com``) get ``GH_TOKEN`` (dropping an
        inherited ``GITHUB_TOKEN``); any other host gets ``GH_ENTERPRISE_TOKEN`` and ``GH_HOST``
        (dropping ``GITHUB_ENTERPRISE_TOKEN``). A failing token command raises
        :class:`~centaur.config.SecretNotFoundError` naming the profile, never its output.
        """
        command = self.profile.gh_token_command
        if command is None:
            return env
        token = run_secret_command(command, label=f'identity "{self.key}" gh_token_command')
        env = dict(env)
        if self.host == "github.com" or self.host.endswith(".ghe.com"):
            env["GH_TOKEN"] = token
            env.pop("GITHUB_TOKEN", None)
        else:
            env["GH_ENTERPRISE_TOKEN"] = token
            env["GH_HOST"] = self.host
            env.pop("GITHUB_ENTERPRISE_TOKEN", None)
        return env

    def ssh_command(self) -> str | None:
        """The ``GIT_SSH_COMMAND`` for network git calls, or None to keep ``~/.ssh/config``."""
        if self.profile.ssh_key is not None:
            key = os.path.expanduser(self.profile.ssh_key)
            return f"ssh -i {shlex.quote(key)} -o IdentitiesOnly=yes"
        return self.profile.ssh_command

    def commit_flags(self) -> tuple[str, ...]:
        """``-c user.name/user.email/user.signingkey`` for the fields the profile sets."""
        flags: list[str] = []
        for name, value in (
            ("user.name", self.profile.user_name),
            ("user.email", self.profile.user_email),
            ("user.signingkey", self.profile.signing_key),
        ):
            if value is not None:
                flags += ["-c", f"{name}={value}"]
        return tuple(flags)

    def redact(self, text: str) -> str:
        """``text`` with the profile's ssh_key path (raw and expanded) replaced by ``<ssh_key>``."""
        key = self.profile.ssh_key
        if key is None:
            return text
        for path in sorted({os.path.expanduser(key), key}, key=len, reverse=True):
            text = text.replace(path, "<ssh_key>")
        return text


def _remote_host_owner(remote: str) -> tuple[str, str, bool] | None:
    """``(host, owner, over_ssh)`` of a remote, or None for ``file://``, a local path or junk.

    ``owner`` is the first path segment (``""`` when there is none). ``over_ssh`` marks the forms
    whose host goes through ssh config (scp-style and ``ssh://``).
    """
    value = remote.strip()
    scheme = _SCHEME.match(value)
    if scheme:
        name = scheme.group(1).lower()
        if name not in ("ssh", "https"):
            return None
        authority, _, path = value[scheme.end() :].partition("/")
        host = authority.rpartition("@")[2].partition(":")[0]
        over_ssh = name == "ssh"
    elif scp := _SCP.match(value):
        _, host, path = scp.groups()
        over_ssh = True
    else:
        return None
    if not _HOST.fullmatch(host):
        return None
    owner = next((segment for segment in path.split("/") if segment), "")
    return host, owner, over_ssh


def _ssh_hostname(alias: str) -> str:
    """The real hostname ssh config maps ``alias`` to (``ssh -G``, local, no network).

    Falls back to ``alias`` when ssh is missing, fails or times out; ssh's output is never logged.
    """
    try:
        proc = subprocess.run(
            ["ssh", "-G", alias], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        _log.info("ssh -G %s could not run; matching identities on the alias", alias)
        return alias
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            field, _, value = line.strip().partition(" ")
            if field.lower() == "hostname" and value.strip():
                return value.strip()
    _log.info("ssh -G %s gave no hostname; matching identities on the alias", alias)
    return alias


def _github_host(remote: str) -> str:
    """The GitHub API host for a clone URL, resolving SSH aliases. Local repos have no host."""
    parts = _remote_host_owner(remote)
    if parts is None:
        return ""
    host, _, over_ssh = parts
    if over_ssh:
        host = _ssh_hostname(host)
    if not _HOST.fullmatch(host):
        raise ValueError("invalid GitHub hostname")
    return host.lower()


def validate_pr_base_repo(target_repo: str, pr_base_repo: str) -> str:
    """Require the validated clone URLs to share a host. Return the canonical host for gh."""
    host = _github_host(target_repo)
    if _github_host(pr_base_repo) != host:
        raise ValueError("pr_base_repo must use the same GitHub host as target_repo")
    return host


def _lookup_identity(
    profiles: Mapping[str, IdentityProfile], host: str, owner: str
) -> Identity | None:
    """The ``<host>/<org>`` profile, else the ``<host>`` default, else None (case-insensitive)."""
    host = host.lower()
    for key in (f"{host}/{owner.lower()}", host) if owner else (host,):
        if key in profiles:
            return Identity(key=key, host=host, profile=profiles[key])
    return None


def resolve_identity(profiles: Mapping[str, IdentityProfile], remote: str) -> Identity | None:
    """The identity profile for ``remote``, or None (no profiles, a local remote, or no match).

    The host comes from the URL; an ssh host (scp-style or ``ssh://``) is resolved to its real
    hostname with ``ssh -G`` first, so an alias such as ``github-public`` matches ``github.com``.
    With no profiles nothing runs.
    """
    if not profiles:
        return None
    parts = _remote_host_owner(remote)
    if parts is None:
        return None
    host, owner, over_ssh = parts
    if over_ssh:
        host = _ssh_hostname(host)
    return _lookup_identity(profiles, host, owner)


def pr_url_identity(profiles: Mapping[str, IdentityProfile], pr_url: str) -> Identity | None:
    """The identity profile for a PR URL's host and owner (no ``ssh -G``), or None."""
    match = _PR_URL.fullmatch(pr_url.strip()) if profiles else None
    if match is None:
        return None
    host, owner, _, _ = match.groups()
    return _lookup_identity(profiles, host, owner)


def _git(
    *args: str,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    input: str | None = None,
) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=None if cwd is None else str(cwd),
            capture_output=True,
            text=True,
            check=True,
            env=env,
            timeout=timeout,
            input=input,
        )
    except FileNotFoundError as exc:  # pragma: no cover - git is a hard prerequisite
        raise GitError("git executable not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        # subprocess.run kills the git child on timeout; a stalled transport (a remote that accepts
        # the connection then stops responding) surfaces as a GitError, never an unbounded hang.
        raise GitError(f"git {' '.join(args)} timed out after {exc.timeout:g}s") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise GitError(f"git {' '.join(args)} failed ({exc.returncode}): {detail}") from exc
    return completed.stdout.strip()


# A push URL that cannot work: set on every checkout's ``origin`` (by the config template) so a
# stray ``git push`` inside a checkout fails loudly. A guard against mistakes, not the security
# boundary — the child has no mirror access, credentials, or GitHub egress anyway.
PUSH_URL_SENTINEL = "no-push://centaur-land-is-the-sole-pusher"

# Hardening prepended to every parent-side git call on a (child-writable) session repo: no hooks,
# no fsmonitor, no untracked cache; ``protocol.file.allow`` lets the mirror fetch from the session.
_SESSION_GIT_FLAGS = (
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.untrackedCache=false",
    "-c",
    "protocol.file.allow=always",
)

# Env vars that redirect git to another repository or inject config/executables. Removed for every
# session git call; ``GIT_CONFIG_GLOBAL``/``GIT_CONFIG_SYSTEM`` (the host's own layers) are kept.
_UNSAFE_GIT_ENV = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
        "GIT_EXEC_PATH",
    }
)


def _scrubbed_git_env() -> dict[str, str]:
    """The inherited environment minus every var that could redirect git or inject config."""
    return {
        key: value
        for key, value in os.environ.items()
        if key not in _UNSAFE_GIT_ENV
        and not key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    }


# Prepended to every network-facing git call against a remote (clone, fetch, ls-remote, the mirror
# push): only ssh, https and file (which covers plain local paths) are allowed, whatever the host
# config or a url rewrite says, so no ``ext::`` or other transport helper can run.
_REMOTE_GIT_FLAGS = (
    "-c",
    "protocol.allow=never",
    "-c",
    "protocol.ssh.allow=always",
    "-c",
    "protocol.https.allow=always",
    "-c",
    "protocol.file.allow=always",
)


def _remote_git(*args: str, cwd: Path | None = None, identity: Identity | None = None) -> str:
    """Run a git command that talks to a remote, over the ssh, https or file transport only.

    When ``identity`` sets an ssh key or command, git runs with that ``GIT_SSH_COMMAND`` (this
    call only), and a failure's message has the key path redacted.
    """
    ssh = identity.ssh_command() if identity is not None else None
    if identity is None or ssh is None:
        return _git(*_REMOTE_GIT_FLAGS, *args, cwd=cwd)
    try:
        return _git(*_REMOTE_GIT_FLAGS, *args, cwd=cwd, env={**os.environ, "GIT_SSH_COMMAND": ssh})
    except GitError as exc:
        raise GitError(identity.redact(str(exc))) from None


def _session_git(*args: str, cwd: Path | None = None, input: str | None = None) -> str:
    """Run git against a session repo (or with one as a fetch source), hardened.

    Hooks and fsmonitor are forced off and config-injecting env vars are removed, so nothing a child
    planted in a checkout executes in the unsandboxed parent. Work-session calls go through
    :func:`_session_repo_git`, which adds the parent-owned git dir. Host global/system config is
    untouched (author, ``commit.gpgsign``, ``user.signingkey`` stay the operator's unless a caller
    passes an identity profile's ``-c user.*`` flags, as :func:`commit_all` does).
    """
    return _git(*_SESSION_GIT_FLAGS, *args, cwd=cwd, env=_scrubbed_git_env(), input=input)


def _config_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _write_session_config(config: Path, *, mirror: Path, branch: str) -> None:
    """Replace the git config file ``config`` with the fixed template (unlinking it first).

    The template carries only what a checkout needs: core format settings, ``origin`` = the mirror
    with the push-URL sentinel, and (for a branch checkout) its upstream. Anything else a clone
    wrote (``core.worktree`` for a separate git dir, for one) is dropped.
    """
    lines = [
        "[core]",
        "\trepositoryformatversion = 0",
        "\tfilemode = true",
        "\tbare = false",
        "\tlogallrefupdates = true",
        '[remote "origin"]',
        f"\turl = {_config_quote(str(mirror))}",
        "\tfetch = +refs/heads/*:refs/remotes/origin/*",
        f"\tpushurl = {PUSH_URL_SENTINEL}",
    ]
    if branch:
        lines += [
            f"[branch {_config_quote(branch)}]",
            "\tremote = origin",
            f"\tmerge = refs/heads/{branch}",
        ]
    if os.path.lexists(config):
        config.unlink()
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _repo_flags(git_dir: Path, path: Path) -> tuple[str, ...]:
    """Explicit repository flags: git never discovers the repo from ``<path>/.git``."""
    return (f"--git-dir={git_dir}", f"--work-tree={path}", "-c", "submodule.recurse=false")


def _session_repo_git(worktree: Worktree, *args: str, input: str | None = None) -> str:
    """Run hardened git (:func:`_session_git`) on a work session's PARENT-OWNED git dir.

    Passes ``--git-dir``/``--work-tree`` explicitly and turns submodule recursion off, so the
    worktree's ``.git`` (child-writable: a gitfile the child can rewrite or replace) is never read.
    Raises :class:`GitError` for a checkout without a parent-owned git dir (a grounding clone).
    """
    if worktree.git_dir is None:
        raise GitError(f"{worktree.path} is not a work session (no parent-owned git dir)")
    flags = _repo_flags(worktree.git_dir, worktree.path)
    return _session_git(*flags, *args, cwd=worktree.path, input=input)


def _clone_from_mirror(
    mirror: Path,
    path: Path,
    *,
    source_ref: str,
    branch: str,
    shallow: bool = False,
    git_dir: Path | None = None,
) -> str:
    """Clone ``mirror`` into ``path`` with its own object store; check out ``origin/<source_ref>``.

    ``--no-hardlinks`` copies every object (a hardlinked object shares its inode with the mirror, so
    a child ``chmod`` + write in the read-write mount would corrupt it); never ``--shared``. A plain
    clone maps the mirror's *local* heads, so the mirror's freshly fetched remote-tracking ref is
    fetched over explicitly. ``branch`` names the branch to create, or ``""`` for a detached
    checkout. ``shallow`` makes a depth-1 clone (over ``file://``, since git ignores ``--depth`` on
    a plain local path) — for read-only reference checkouts. With ``git_dir`` (a work session) the
    repository lives there (``--separate-git-dir``; ``<path>/.git`` is only a gitfile) and every
    later call names it explicitly. Returns the checked-out HEAD sha.
    """
    depth = ["--depth", "1"] if shallow else []
    source = mirror.resolve().as_uri() if shallow else str(mirror)
    separate = [f"--separate-git-dir={git_dir}"] if git_dir is not None else []
    _session_git("clone", "--no-hardlinks", "--no-checkout", *separate, *depth, source, str(path))
    repo = _repo_flags(git_dir, path) if git_dir is not None else ()
    tracking = f"refs/remotes/origin/{source_ref}"
    _session_git(*repo, "fetch", "--no-tags", *depth, "origin", f"+{tracking}:{tracking}", cwd=path)
    if branch:
        _session_git(*repo, "checkout", "-q", "-B", branch, f"origin/{source_ref}", cwd=path)
    else:
        _session_git(*repo, "checkout", "-q", "--detach", f"origin/{source_ref}", cwd=path)
    config = (git_dir if git_dir is not None else path / ".git") / "config"
    _write_session_config(config, mirror=mirror, branch=branch)
    return _session_git(*repo, "rev-parse", "HEAD", cwd=path).strip()


class _GhFailed(GitError):
    """A ``gh`` command exited non-zero; carries the exit code and stderr for callers to branch."""

    def __init__(self, message: str, *, returncode: int, detail: str) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.detail = detail


def _gh_env(identity: Identity | None = None, *, host: str = "") -> dict[str, str]:
    """The process environment with ``GH_CONFIG_DIR`` always pinned, for every ``gh`` call.

    ``gh`` reads its hosts/auth config from ``$GH_CONFIG_DIR``, else ``$XDG_CONFIG_HOME/gh``, else
    ``~/.config/gh``. Under a service manager or a dev tree that redirects
    ``XDG_CONFIG_HOME``, the middle rule points ``gh`` at an empty dir and it fails with "not a
    known GitHub host" / "run gh auth login". So: a pre-set ``GH_CONFIG_DIR`` is honoured as-is;
    otherwise it is pinned to ``$XDG_CONFIG_HOME/gh`` when that dir already holds a ``hosts.yml``
    (an operator who deliberately keeps gh there), else to the operator's ``~/.config/gh``.

    Inherited enterprise tokens are global to gh. Only pass them to the host explicitly named by
    GH_HOST. Profile credentials are applied after checking the destination.
    """
    env = dict(os.environ)
    env.pop("GH_REPO", None)
    if not host or env.get("GH_HOST", "").lower() != host:
        env.pop("GH_HOST", None)
        env.pop("GH_ENTERPRISE_TOKEN", None)
        env.pop("GITHUB_ENTERPRISE_TOKEN", None)
    if identity and host and identity.host != host:
        raise ValueError("GitHub destination does not match the identity host")
    if not env.get("GH_CONFIG_DIR"):
        xdg = env.get("XDG_CONFIG_HOME")
        if xdg and (Path(xdg) / "gh" / "hosts.yml").is_file():
            env["GH_CONFIG_DIR"] = str(Path(xdg) / "gh")
        else:
            env["GH_CONFIG_DIR"] = str(Path.home() / ".config" / "gh")
    return env if identity is None else identity.gh_env(env)


def _gh(
    *args: str, cwd: Path | None = None, identity: Identity | None = None, host: str = ""
) -> str:
    """Run a ``gh`` command with :func:`_gh_env`, reusing the host's GitHub auth.

    The single ``gh`` subprocess sink in this module. ``identity`` (the task's profile) supplies
    the token when it sets one. Raises :class:`GitError` on failure.
    """
    if identity and not host:
        raise ValueError("cannot apply a GitHub profile without an explicit destination")
    env = _gh_env(identity, host=host)
    try:
        completed = subprocess.run(
            ["gh", *args],
            cwd=None if cwd is None else str(cwd),
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    except FileNotFoundError as exc:
        raise GitError("gh executable not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise _GhFailed(
            f"gh {' '.join(args)} failed ({exc.returncode}): {detail}",
            returncode=exc.returncode,
            detail=detail,
        ) from exc
    return completed.stdout.strip()


def _repo_parts(remote: str) -> tuple[str, str, str]:
    """``(host, owner, repo)`` of a clone URL: scp ``git@host:o/r.git``, ``scheme://[u@]host[:port]/o/r``
    or bare ``host/o/r``. Raises :class:`GitError` on anything else.

    A ``scheme://`` URL is parsed separately from scp syntax so an explicit SSH port is dropped: in
    ``ssh://git@host:2222/o/r`` the ``:port`` is an authority separator, not the scp ``host:path``
    colon, so splitting on both ``:`` and ``/`` (as scp needs) would otherwise yield four parts and
    reject a valid URL. scp syntax cannot carry a port, so a ported remote arrives in this
    ``ssh://`` form.
    """
    trimmed = remote.strip().removesuffix("/").removesuffix(".git")
    scheme = re.match(r"^[a-z+]+://", trimmed)
    if scheme:
        # scheme://[user@]host[:port]/owner/repo -> drop the authority's user@ and :port, then the
        # remainder is a plain slash path.
        authority, _, path = trimmed[scheme.end() :].partition("/")
        host = authority.split("@", 1)[-1].split(":", 1)[0]
        parts = [host, *(segment for segment in path.split("/") if segment)]
    else:
        without_user = trimmed.split("@", 1)[-1]
        parts = [segment for segment in re.split(r"[:/]", without_user) if segment]
    if len(parts) != 3:
        raise GitError(f"not a recognisable host/owner/repo clone url: {remote!r}")
    host, owner, repo = parts
    return host, owner, repo


def gh_repo_slug(remote: str, *, host: str = "") -> str:
    """The ``HOST/OWNER/REPO`` form ``gh --repo`` takes, from a clone URL (not ``repo_name``'s
    sanitized ``owner__repo`` directory key). Use the resolved API host for SSH aliases."""
    git_host, owner, repo = _repo_parts(remote)
    return f"{host or git_host}/{owner}/{repo}"


PR_BASE_ORIGIN = "origin"
"""The ``pr_base_repo`` override value that keeps the PR on the fork ``origin`` (no inference)."""


@dataclass(frozen=True)
class PrTarget:
    """Where a PR is opened: within ``origin`` (the default, ``repo == ""``) or a fork's parent.

    ``repo`` is the parent's ``HOST/OWNER/REPO`` (``gh --repo``), ``owner`` the fork owner for the
    cross-fork ``<owner>:<branch>`` head, and ``parent_remote`` the parent's clone URL (used only to
    resolve its default branch when no ``target_branch`` is pinned). ``owner_is_org`` is True when
    the fork owner is a GitHub organization: ``gh pr create --head <org>:<branch>`` is rejected by
    gh (cli/cli#10093), so :func:`open_pull_request` creates such a PR via the REST API instead,
    which accepts an org-qualified head. For within-origin PRs ``origin_repo`` pins the canonical
    destination for gh while keeping the head unqualified.
    """

    repo: str = ""
    owner: str = ""
    parent_remote: str = ""
    owner_is_org: bool = False
    origin_repo: str = ""

    @property
    def host(self) -> str:
        """The explicit gh destination, empty for local mirrors."""
        return (self.repo or self.origin_repo).partition("/")[0].lower()

    def head(self, branch: str) -> str:
        """``<owner>:<branch>`` against a parent, else the bare ``<branch>``."""
        return f"{self.owner}:{branch}" if self.repo else branch

    def repo_args(self) -> tuple[str, ...]:
        """Pin gh to the selected parent or origin, including when Git uses an SSH alias."""
        slug = self.repo or self.origin_repo
        return ("--repo", slug) if slug else ()


def resolve_pr_target(
    target_repo: str, *, override: str = "", identity: Identity | None = None
) -> PrTarget:
    """Resolve the PR destination before land commits or pushes to ``target_repo``.

    * ``override == PR_BASE_ORIGIN`` (``"origin"``): stay within origin; no ``gh`` call.
    * ``override`` is a clone URL: that repo is the base (``--repo`` its slug, head
      ``<target-owner>:<branch>``). An override naming ``target_repo`` itself is
      within origin. The fork owner's organization-ness is still probed (one ``gh repo view``) so
      :func:`open_pull_request` picks the right create path for an org-owned fork; a probe failure
      leaves ``owner_is_org`` False (the common user-fork case).
    * Otherwise ``gh`` infers it: ``gh repo view <target> --json isFork,parent,isInOrganization``;
      a fork targets its immediate parent (same host as ``target_repo``), and ``isInOrganization``
      marks an org-owned fork.

    A host mismatch is fatal, including on a previously persisted manifest. A non-fork or a
    failed fork probe uses the origin. Every ``gh`` call runs as the task's profile.
    """
    override = override.strip()
    if override and override != PR_BASE_ORIGIN:
        try:
            override = validate_remote(override, field="pr_base_repo")
        except ValueError:
            override = PR_BASE_ORIGIN
    host = (
        validate_pr_base_repo(target_repo, override)
        if override and override != PR_BASE_ORIGIN
        else _github_host(target_repo)
    )
    if not host:
        return PrTarget()  # Local Git paths cannot name a GitHub repository.
    if identity and identity.host != host:
        raise ValueError("target_repo does not match the identity host")
    git_host, owner, repo = _repo_parts(target_repo)
    origin = PrTarget(origin_repo=f"{host}/{owner}/{repo}")
    if override == PR_BASE_ORIGIN:
        return origin
    try:
        if override:
            if repo_name(override) == repo_name(target_repo):
                return origin
            return PrTarget(
                repo=gh_repo_slug(override, host=host),
                owner=owner,
                parent_remote=override,
                owner_is_org=_owner_is_org(origin, identity=identity),
            )
        fields = "isFork,parent,isInOrganization"
        view = json.loads(
            _gh("repo", "view", origin.origin_repo, "--json", fields, identity=identity, host=host)
        )
        parent = view.get("parent") if view.get("isFork") is True else None
        if not parent:
            _log.info("%s is not a fork; the PR is opened within origin", target_repo)
            return origin
        login, name = parent["owner"]["login"], parent["name"]
        if not (isinstance(login, str) and isinstance(name, str) and login and name):
            raise ValueError(f"unexpected gh repo view parent: {parent!r}")
        owner_is_org = view.get("isInOrganization") is True
    except (GitError, ValueError, KeyError, TypeError, AttributeError) as exc:
        _log.info(
            "fork detection for %s failed (%s); the PR is opened within origin", target_repo, exc
        )
        return origin
    return PrTarget(
        repo=f"{host}/{login}/{name}",
        owner=owner,
        parent_remote=f"git@{git_host}:{login}/{name}.git",
        owner_is_org=owner_is_org,
    )


def _owner_is_org(origin: PrTarget, *, identity: Identity | None = None) -> bool:
    """Whether the origin's owner is a GitHub organization (one ``gh repo view``, False on error).

    Used only to choose :func:`open_pull_request`'s create path for an override-set fork target: an
    org-owned fork needs the REST create path (``gh pr create --head <org>:<branch>`` is rejected).
    Best-effort — any failure degrades to the user-fork ``gh pr create`` path.
    """
    try:
        view = json.loads(
            _gh(
                "repo",
                "view",
                origin.origin_repo,
                "--json",
                "isInOrganization",
                identity=identity,
                host=origin.host,
            )
        )
        return bool(view.get("isInOrganization") is True)
    except (GitError, ValueError, KeyError, TypeError) as exc:
        _log.info(
            "org-owner probe for %s failed (%s), assuming a user fork", origin.origin_repo, exc
        )
        return False


@contextmanager
def _repo_lock(locks_dir: Path, name: str) -> Iterator[None]:
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / f"{name}.lock"
    with lock_path.open("w") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def session_lock(locks_dir: Path, task_id: str) -> Iterator[None]:
    """Hold a work session's lock for the duration of a tool run; fail fast if already held.

    Keyed ``<task_id>`` and acquired ``LOCK_EX | LOCK_NB`` (non-blocking): the tools that share a
    session (implement, verify, land, and abandon) must serialise — they mutate one tree and one
    branch — but a concurrent run on the SAME session is a user error, not something to queue on.
    One task targets exactly one repo (see AGENTS.md), so the task id alone names the session. On
    contention this raises :class:`SessionBusyError`
    immediately rather than blocking, so the caller reports "a run is already active". This is
    SEPARATE from :func:`_repo_lock`, which only guards the short git-mutation critical section;
    different tasks never contend, so cross-session parallelism is untouched.
    """
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / f"session-{task_id}.lock"
    handle = lock_path.open("w")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            raise SessionBusyError(
                f"a run is already active on this work session ({task_id})"
            ) from exc
        raise
    try:
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def default_branch(mirror: Path) -> str:
    """Resolve the mirror's default branch from ``origin/HEAD``, falling back to ``main``."""
    return _default_branch(mirror)


def _default_branch(mirror: Path) -> str:
    """:func:`default_branch`'s implementation; in-module callers use it directly."""
    try:
        ref = _git("symbolic-ref", "--short", "refs/remotes/origin/HEAD", cwd=mirror)
    except GitError:
        return "main"
    return ref.split("/", 1)[-1] if "/" in ref else ref


def remote_branch_exists(mirror: Path, branch: str, *, identity: Identity | None = None) -> bool:
    """Whether ``branch`` exists on the mirror's ``origin`` remote (queried authoritatively).

    ``branch`` is checked with :func:`validate_branch` (``ValueError``) and queried as the full
    ``refs/heads/<branch>`` ref, so it is matched exactly and never parsed as a git option.
    """
    branch = validate_branch(branch, field="branch")
    return bool(
        _remote_git(
            "ls-remote", "--heads", "origin", f"refs/heads/{branch}", cwd=mirror, identity=identity
        ).strip()
    )


def _fetch_branch(mirror: Path, branch: str, *, identity: Identity | None = None) -> None:
    """Fetch ``origin/<branch>`` into the mirror with a full refspec (never parsed as an option)."""
    _remote_git(
        "fetch",
        "origin",
        f"+refs/heads/{branch}:refs/remotes/origin/{branch}",
        cwd=mirror,
        identity=identity,
    )


def remote_default_branch(remote: str, *, identity: Identity | None = None) -> str:
    """Resolve a remote's default branch with ``git ls-remote --symref`` — no clone.

    Reads the remote ``HEAD`` symref authoritatively in one network call
    (``ref: refs/heads/<name>``), falling back to ``main`` if the remote reports no symref or the
    call fails. Used to resolve the target branch (plan identity + PR base) before any checkout
    exists. ``remote`` is checked with :func:`validate_remote` first: an invalid one raises
    ``ValueError`` rather than falling back.
    """
    remote = validate_remote(remote)
    try:
        output = _remote_git("ls-remote", "--symref", "--", remote, "HEAD", identity=identity)
    except GitError:
        return "main"
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("ref:") and line.endswith("HEAD"):
            # Format: ``ref: refs/heads/<name>\tHEAD``
            ref = line[len("ref:") :].strip().split()[0]
            return ref.split("/", 2)[-1] if ref.startswith("refs/heads/") else ref
    return "main"


def context_remote(ref: str) -> str:
    """The git remote for a ``context_repos`` entry: a full clone URL, or a ``host/org/repo`` ref.

    A clone URL (anything with ``://``, an scp-style ``user@host:path``, or an absolute local path)
    passes through :func:`validate_remote`. A bare ``host/org/repo`` reference (optionally ending
    ``.git``) maps to ``git@host:org/repo.git`` (SSH, as manifests store ``target_repo``), which is
    validated too. Anything else raises :class:`ValueError`.
    """
    ref = ref.strip()
    if "://" in ref or "::" in ref or ref.startswith(("/", "-")) or _SCP.match(ref):
        return validate_remote(ref, field="context repo")
    parts = ref.removesuffix(".git").split("/")
    if len(parts) < 3 or not all(parts) or "." not in parts[0] or any(" " in p for p in parts):
        raise ValueError(
            f"context repo {ref!r} is neither a clone URL nor a host/org/repo reference"
        )
    host, path = parts[0], "/".join(parts[1:])
    return validate_remote(f"git@{host}:{path}.git", field="context repo")


def sync_mirror(
    remote: str,
    *,
    repos_dir: Path,
    locks_dir: Path,
    base: str | None = None,
    identity: Identity | None = None,
) -> Path:
    """Clone ``remote`` under ``repos_dir`` if absent, otherwise fetch it. Returns the mirror path.

    The default branch is always fetched. When ``base`` names a different branch it is verified to
    exist on the remote (raising :class:`GitError` if not) and fetched too, so a worktree can be
    branched off it.

    ``remote`` and ``base`` are checked first (:func:`validate_remote`, :func:`validate_branch`;
    ``ValueError`` before any git runs), so a stored manifest row cannot inject a git option; the
    remote is passed after ``--`` and branches as full refspecs. Every call that talks to the remote
    is restricted to the ssh, https and file transports, and runs with ``identity``'s ssh settings.

    The whole clone-or-update runs under a per-repo ``flock`` so parallel callers don't collide.
    """
    remote = validate_remote(remote)
    if base:
        base = validate_branch(base, field="base")
    name = repo_name(remote)
    mirror = _storage_path(repos_dir, name)
    with _repo_lock(locks_dir, name):
        if (mirror / ".git").is_dir():
            # repo_name() keys the mirror by the last two path segments (org/repo), so distinct
            # remotes that share them (github.com/acme/brain vs gitlab.com/acme/brain, or a context
            # repo colliding with the target) map to the same directory. Refuse to fetch — and so
            # to serve — a mirror whose origin is a different remote, which would silently expose
            # the wrong repository's contents.
            existing = _git("remote", "get-url", "origin", cwd=mirror)
            if _canonical_remote(existing) != _canonical_remote(remote):
                raise GitError(
                    f"mirror {name!r} already exists for a different remote ({existing!r}); "
                    f"refusing to reuse it for {remote!r}"
                )
            _remote_git("fetch", "--prune", "origin", cwd=mirror, identity=identity)
        else:
            repos_dir.mkdir(parents=True, exist_ok=True)
            _remote_git("clone", "--", remote, str(mirror), identity=identity)
        branch = _default_branch(mirror)
        _fetch_branch(mirror, branch, identity=identity)
        if base and base != branch:
            if not remote_branch_exists(mirror, base, identity=identity):
                raise GitError(f"branch {base!r} does not exist on {remote}")
            _fetch_branch(mirror, base, identity=identity)
    return mirror


def create_worktree(
    remote: str,
    *,
    repos_dir: Path,
    worktrees_dir: Path,
    locks_dir: Path,
    base: str | None = None,
    shallow: bool = False,
    identity: Identity | None = None,
) -> Worktree:
    """Sync the mirror and create a fresh, ephemeral isolated clone off the current base.

    The clone lives at ``<worktrees>/<name>/<uuid>`` — a unique path per call, so concurrent runs
    never collide and the caller does not need to serialise. ``sync_mirror`` fetches first, so the
    clone always reflects the latest ``base`` (no stale-grounding bug, no reuse/refresh logic).
    The caller is responsible for :func:`remove_worktree` when the run ends.

    The clone is a **detached** checkout at the base, holding no branch, which suits read-only
    grounding: nothing to push, and no branch to collide with another checkout.

    ``base`` (default: the repo's default branch) is verified to exist and fetched by
    :func:`sync_mirror`. ``shallow=True`` makes a depth-1 clone (the read-only context-repo
    checkouts). ``identity`` is the remote's profile, used for the mirror sync's transport. The
    returned :class:`Worktree` carries ``head_sha``, the commit it was created at.
    """
    mirror = sync_mirror(
        remote, repos_dir=repos_dir, locks_dir=locks_dir, base=base, identity=identity
    )
    name = repo_name(remote)
    path = _storage_path(worktrees_dir, name, uuid.uuid4().hex)
    source_ref = base or _default_branch(mirror)
    with _repo_lock(locks_dir, name):
        path.parent.mkdir(parents=True, exist_ok=True)
        head_sha = _clone_from_mirror(
            mirror, path, source_ref=source_ref, branch="", shallow=shallow
        )
    return Worktree(repo=name, mirror=mirror, path=path, branch="", head_sha=head_sha)


def remove_worktree(worktree: Worktree) -> None:
    """Remove a checkout's directory (best-effort), leaving the mirror intact.

    Every run calls this when it ends to drop its unique clone. Errors are swallowed: a leftover
    directory is harmless (the next run uses a fresh uuid path), so cleanup failure is non-fatal —
    worst case a stale directory lingers until manually removed.
    """
    remove_session_dir(worktree.path)


@dataclass
class WorkSession:
    """A persistent, reusable task checkout plus its durable manifest row.

    ``worktree`` is the git checkout under ``worktrees/<repo>/<task_id>`` (reused across calls);
    ``manifest`` is the parent-side :class:`~centaur.state.Manifest` (the ``state.db`` row). The
    manifest carries only irreducible identity + the pins (``target_repo``/``target_branch``/
    ``base_sha``); the repo guide, verify verdict, PR url and pushed sha are NOT on it (the guide is
    its own ``repo_guide`` table; the rest are a projection over the toollog event log / git).

    ``reused`` is True when the stable local checkout ALREADY existed and was attached as-is (the
    end-to-end-local carrier), False when it was freshly created or reconstructed from the remote
    branch. implement uses it to skip re-bootstrapping an environment a prior run already built in
    place (the venv/deps are still on disk; the repo_guide cache already carries the commands).

    ``identity`` is the task's resolved profile (None: today's host identity), reused by every
    later gh, push and commit call on the session.
    """

    worktree: Worktree
    manifest: Manifest
    reused: bool = False
    identity: Identity | None = None


def session_worktree_path(worktrees_dir: Path, repo_key: str, task_id: str) -> Path:
    """Stable per-``(repo, task_id)`` checkout path (no uuid): one session per pair."""
    return _storage_path(worktrees_dir, repo_key, task_id)


def session_git_dir(gitdirs_dir: Path, repo_key: str, task_id: str) -> Path:
    """The session's parent-owned git dir, outside every sandbox write grant."""
    return _storage_path(gitdirs_dir, repo_key, task_id)


def remove_session_dir(path: Path, *, best_effort: bool = True) -> None:
    """Remove one validated checkout or git directory without following a swapped symlink.

    Open the storage root and repo directory with O_NOFOLLOW. The descriptor pins the repo
    directory while rmtree checks and removes the final component.
    """
    _validate_repo_key(path.parent.name)
    validate_task_id(path.name)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        with contextlib.ExitStack() as stack:
            root = os.open(path.parent.parent, flags)
            stack.callback(os.close, root)
            repo = os.open(path.parent.name, flags, dir_fd=root)
            stack.callback(os.close, repo)
            shutil.rmtree(path.name, dir_fd=repo)
    except OSError:
        if not best_effort:
            raise


def open_work_session(
    remote: str,
    task_id: str,
    *,
    repos_dir: Path,
    worktrees_dir: Path,
    gitdirs_dir: Path,
    locks_dir: Path,
    state_db: Path,
    base: str | None = None,
    identity: Identity | None = None,
) -> WorkSession:
    """Attach to the work session for a task: reuse the checkout, or reconstruct it.

    An abandoned task is refused with :class:`~centaur.state.TaskAbandonedError` (abandon is
    terminal).

    Resolution (see the work-session guardrails in AGENTS.md):

    * **Reuse** — if the stable checkout and its parent-owned git dir (:func:`session_git_dir`)
      both exist, use them AS-IS (committed + dirty state). The layout is decided from the git dir
      alone: whatever the worktree's ``.git`` is now (a gitfile, a child-made directory, nothing)
      is ignored. The parent-owned HEAD must still point to the task branch.
    * **Old layout** — a checkout without a parent-owned git dir (an in-tree ``.git`` directory or
      a leftover gitfile) is refused with :class:`GitError` telling the operator to remove it; it
      is reconstructed from ``origin/<branch>`` on the next run. There is no conversion.
    * **Reconstruct** — if absent but ``origin/<branch>`` exists remotely, fetch it into the mirror
      and clone that branch: a handoff/resume reaches the same COMMITTED tree ``land`` pushed.
    * **Create** — otherwise clone a fresh branch named for the task off ``origin/<base>``.

    Created and reconstructed checkouts are isolated clones (:func:`_clone_from_mirror`) whose git
    dir lives under ``gitdirs_dir``; a stale git dir with no worktree (an interrupted clone) is
    removed first.

    The ``state.db`` manifest row is the authoritative identity binding. It is upserted here: the
    ``task_id -> repo`` binding plus ``target_branch`` (pinned at creation) and ``base_sha`` (the
    FIXED pin, set once on the first creation that makes a worktree, NEVER advanced). An existing
    row keeps its ``base_sha`` and ``target_branch``. The caller is expected to hold
    :func:`session_lock` for the run. ``identity`` is used for every remote git call and carried on
    the returned session.
    """
    name = repo_name(remote)
    branch = branch_name(task_id)
    path = session_worktree_path(worktrees_dir, name, task_id)
    existing = state.get_manifest(state_db, task_id)
    if existing is not None and existing.abandoned:
        # Re-checked here, under the caller's session lock: a task abandoned between a tool's gate
        # and its lock must not get a checkout recreated.
        raise state.TaskAbandonedError(task_id)

    git_dir = session_git_dir(gitdirs_dir, name, task_id)
    if os.path.lexists(path) and git_dir.is_dir():
        # Reuse the existing local checkout as-is; the parent-owned git dir carries HEAD.
        mirror = sync_mirror(remote, repos_dir=repos_dir, locks_dir=locks_dir, identity=identity)
        worktree = Worktree(repo=name, mirror=mirror, path=path, branch=branch, git_dir=git_dir)
        head_sha = session_head_sha(worktree)
        worktree = replace(worktree, head_sha=head_sha)
        # base_sha is the FIXED pin: keep an existing one, set it to this head only when the
        # manifest row never had one (e.g. created by manifest_create, which does no git).
        base_sha = existing.base_sha if existing is not None and existing.base_sha else head_sha
        target_branch = existing.target_branch if existing is not None else (base or "")
        manifest = _persist_manifest(
            state_db, task_id, remote, base_sha=base_sha, target_branch=target_branch
        )
        return WorkSession(worktree=worktree, manifest=manifest, reused=True, identity=identity)
    if os.path.lexists(path):
        raise GitError(
            f"{path} predates the parent-owned git dir layout; remove the local checkout and rerun "
            f"(it is reconstructed from origin/{branch})"
        )

    # No local checkout: reconstruct from the remote branch if it exists, else create fresh.
    mirror = sync_mirror(
        remote, repos_dir=repos_dir, locks_dir=locks_dir, base=base, identity=identity
    )
    reconstruct = remote_branch_exists(mirror, branch, identity=identity)
    target_branch = (
        existing.target_branch
        if existing is not None and existing.target_branch
        else (base or _default_branch(mirror))
    )
    with _repo_lock(locks_dir, name):
        path.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(git_dir):
            remove_session_dir(git_dir, best_effort=False)  # interrupted clone with no worktree
        git_dir.parent.mkdir(parents=True, exist_ok=True)
        if reconstruct:
            _fetch_branch(mirror, branch, identity=identity)
            source_ref = branch
        else:
            source_ref = target_branch
        head_sha = _clone_from_mirror(
            mirror, path, source_ref=source_ref, branch=branch, git_dir=git_dir
        )
    worktree = Worktree(
        repo=name, mirror=mirror, path=path, branch=branch, head_sha=head_sha, git_dir=git_dir
    )
    base_sha = existing.base_sha if existing is not None and existing.base_sha else head_sha
    manifest = _persist_manifest(
        state_db, task_id, remote, base_sha=base_sha, target_branch=target_branch
    )
    return WorkSession(worktree=worktree, manifest=manifest, reused=False, identity=identity)


def _persist_manifest(
    state_db: Path,
    task_id: str,
    remote: str,
    *,
    base_sha: str,
    target_branch: str,
) -> Manifest:
    """Upsert the authoritative manifest row and return it (fatal on exhausted retries).

    ``base_sha`` is the resolved fixed pin (an existing one is preserved by the caller, never
    re-pinned here). ``pr_base_repo`` is left empty, which :func:`centaur.state.put_manifest`
    treats as "keep the stored one", so an override recorded at creation survives. The write is
    authoritative: a failure raises :class:`~centaur.state.StateError` and fails the tool,
    since nothing downstream can run without the identity binding.
    """
    return state.put_manifest(
        state_db,
        Manifest(
            task_id=task_id,
            target_repo=remote,
            target_branch=target_branch,
            base_sha=base_sha,
        ),
    )


def remove_work_session(session: WorkSession) -> None:
    """Remove the session's LOCAL checkout and git dir (best-effort), keeping mirror and manifest.

    Called by ``land`` on success (or an explicit discard). Only the local working directory and
    its parent-owned git dir are dropped: any commits ``land`` pushed to ``origin/<branch>`` are
    untouched, so a later reconstruction yields the same committed tree. The durable ``state.db``
    manifest row SURVIVES — it is the canonical identity + ``base_sha`` pin, and the work-state
    projection reads it to report a landed task. Like :func:`remove_worktree`, errors are eaten.
    """
    remove_worktree(session.worktree)
    if session.worktree.git_dir is not None:
        remove_session_dir(session.worktree.git_dir)


def copy_session_index(worktree: Worktree, scratch: Path) -> Path:
    """Copy the session's index into ``scratch`` for one turn; return the copy's path.

    The turn gets it as ``GIT_INDEX_FILE``, so ``git restore`` and ``git checkout -- <path>`` work
    while the parent-owned git dir (refs, objects, the real index) stays read-only to it. The copy
    is discarded with the scratch dir; the parent's index stays authoritative.
    """
    if worktree.git_dir is None:
        raise GitError(f"{worktree.path} is not a work session (no parent-owned git dir)")
    copy = scratch / "git-index"
    shutil.copyfile(worktree.git_dir / "index", copy)
    return copy


def worktree_has_changes(worktree: Worktree) -> bool:
    """Whether the session has any uncommitted change (staged, unstaged, or untracked).

    Runs on the parent-owned git dir (:func:`_session_repo_git`) and never descends into a nested
    repo or submodule (``--ignore-submodules=all``), so no child-planted filter runs.
    """
    status = _session_repo_git(worktree, "status", "--porcelain", "--ignore-submodules=all")
    return bool(status.strip())


_GITLINK_MODE = "160000"


def _index_gitlinks(worktree: Worktree) -> set[str]:
    """The gitlink paths in the parent-owned index."""
    listing = _session_repo_git(worktree, "ls-files", "-s", "-z")
    # Each entry: "<mode> <sha> <stage>\t<path>".
    return {
        entry.split("\t", 1)[1]
        for entry in listing.split("\0")
        if entry.startswith(f"{_GITLINK_MODE} ")
    }


def _head_gitlinks(worktree: Worktree) -> set[str]:
    """The gitlink paths in the session's HEAD tree."""
    listing = _session_repo_git(worktree, "ls-tree", "-r", "-z", "HEAD")
    # Each entry: "<mode> <type> <sha>\t<path>".
    return {
        entry.split("\t", 1)[1]
        for entry in listing.split("\0")
        if entry.startswith(f"{_GITLINK_MODE} ")
    }


def _nested_git_entries(root: Path, *, skip: set[str]) -> list[str]:
    """Relative paths of directories below ``root`` holding a ``.git`` (dir, file or symlink).

    Never follows symlinks and never enters a ``skip`` path (a gitlink the parent already knows).
    An early, readable refusal only: a nested repo planted after this walk is caught from the
    parent's own index in :func:`commit_all`.
    """
    found: list[str] = []
    for current, dirs, files in os.walk(root, followlinks=False):
        rel = Path(current).relative_to(root).as_posix()
        if rel == ".":
            dirs[:] = [d for d in dirs if d != ".git" and d not in skip]
            continue
        if ".git" in dirs or ".git" in files:
            found.append(rel)
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if f"{rel}/{d}" not in skip]
    return sorted(found)


def _require_session_branch(worktree: Worktree) -> None:
    """Refuse a host-side branch switch or detached HEAD, even at the same commit."""
    try:
        ref = _session_repo_git(worktree, "symbolic-ref", "HEAD")
    except GitError as exc:
        raise GitError(
            f"{worktree.path} has a detached or unreadable HEAD. "
            f"Restore the task branch {worktree.branch!r} before continuing."
        ) from exc
    if ref != f"refs/heads/{worktree.branch}":
        raise GitError(
            f"{worktree.path} is on {ref!r}. Restore the task branch {worktree.branch!r} "
            "before continuing."
        )


def commit_all(
    worktree: Worktree, message: str, *, body: str = "", identity: Identity | None = None
) -> None:
    """Stage every change in the session (including new files) and commit it.

    ``message`` is the subject; a non-empty ``body`` becomes the commit body (a second ``-m``).
    The commit is authored, committed, and signed as the host operator: no author override unless
    an identity profile sets one. When ``identity`` sets ``user_name``, ``user_email`` or
    ``signing_key``, the commit passes ``-c user.name``/``user.email``/``user.signingkey`` for
    those fields only; everything else (the unset fields, ``gpg.format``, ``commit.gpgsign``) stays
    the host's. Centaur is an extension of the local operator and deliberately takes no commit
    attribution. No ``GIT_AUTHOR_*``, ``GIT_COMMITTER_*``, or signing override is ever passed.

    Git requires the task branch before staging on the parent-owned git dir.
    Nested repos never run anything. Every gitlink path in the parent's index and HEAD is excluded
    (a real submodule's gitlink stays as the base has it), and a gitlink the HEAD tree does not
    have (a nested repo ``add`` picked up) is unstaged and refused with :class:`GitError`. A nested
    ``.git`` found by a filesystem walk is refused before staging, for a readable error.
    """
    known = _index_gitlinks(worktree) | _head_gitlinks(worktree)
    nested = _nested_git_entries(worktree.path, skip=known)
    if nested:
        raise GitError(
            f"{worktree.path} holds nested git repositories ({', '.join(nested)}); remove them "
            f"or add them to .gitignore"
        )
    excludes = [f":(exclude,literal){path}" for path in sorted(known)]
    _require_session_branch(worktree)
    _session_repo_git(worktree, "add", "-A", "--", ".", *excludes)
    added = _index_gitlinks(worktree) - _head_gitlinks(worktree)
    if added:
        unstage = "".join(f"0 {'0' * 40}\t{path}\n" for path in sorted(added))
        _session_repo_git(worktree, "update-index", "--index-info", input=unstage)
        raise GitError(
            f"{worktree.path} holds nested git repositories ({', '.join(sorted(added))}); "
            f"they were not committed"
        )
    args = [*(identity.commit_flags() if identity is not None else ()), "commit", "-m", message]
    if body:
        args += ["-m", body]
    _session_repo_git(worktree, *args)


def commit_all_if_changed(
    worktree: Worktree, message: str, *, body: str = "", identity: Identity | None = None
) -> bool:
    """Commit all changes only when there are any; return whether a commit was made.

    ``git commit`` fails on an empty index, so a stage that produced no change (a no-op re-run, or a
    change already committed) must not be committed. Used by ``implement`` finalize (with the run's
    summary as ``body``) and ``land`` (title-only). Hardened like :func:`commit_all`.
    """
    if not worktree_has_changes(worktree):
        return False
    commit_all(worktree, message, body=body, identity=identity)
    return True


def session_head_sha(worktree: Worktree) -> str:
    """Read the parent-owned HEAD only if it still names the task branch."""
    _require_session_branch(worktree)
    return _session_repo_git(worktree, "rev-parse", "HEAD").strip()


def push_session_branch(
    worktree: Worktree,
    *,
    expected_sha: str | None = None,
    locks_dir: Path | None = None,
    identity: Identity | None = None,
) -> None:
    """Push the exact session commit to ``origin/<branch>`` via the mirror.

    The parent fetches the session branch into the mirror's private
    ``refs/centaur/sessions/<branch>`` ref. Both that ref and the live task branch must match
    ``expected_sha`` (defaults to the session HEAD before fetch). Push the verified SHA without
    force and remove the private ref. The private namespace never collides with the mirror's
    checked-out branch and is outside ``fetch --prune``. Only ``workflows/land.py`` calls this,
    passing ``locks_dir`` so the mirror-side handoff runs under the per-repo :func:`_repo_lock`
    (the private ref is per-branch, so it is safe without). The mirror push runs with
    ``identity``'s ssh settings.
    """
    branch = worktree.branch
    if not branch:
        raise GitError(f"{worktree.path} is detached; there is no session branch to push")
    if worktree.git_dir is None:
        raise GitError(f"{worktree.path} is not a work session (no parent-owned git dir)")
    private = f"refs/centaur/sessions/{branch}"
    mirror = worktree.mirror
    lock = (
        _repo_lock(locks_dir, worktree.repo) if locks_dir is not None else contextlib.nullcontext()
    )
    with lock:
        if expected_sha is None:
            expected_sha = session_head_sha(worktree)
        _session_git(
            "-C",
            str(mirror),
            "fetch",
            "--no-tags",
            str(worktree.git_dir),
            f"+refs/heads/{branch}:{private}",
        )
        # A push updates the mirror's remote-tracking ref for the branch; it is put back as it was,
        # so the handoff leaves the mirror's refs unchanged (sync_mirror fetches what it needs).
        tracking = f"refs/remotes/origin/{branch}"
        try:
            before = _git("rev-parse", "--verify", "-q", tracking, cwd=mirror)
        except GitError:
            before = ""
        try:
            fetched = _git("rev-parse", "--verify", private, cwd=mirror)
            if fetched != expected_sha or session_head_sha(worktree) != expected_sha:
                raise GitError(f"task branch {branch!r} changed during handoff. Nothing pushed.")
            _remote_git(
                "push", "origin", f"{fetched}:refs/heads/{branch}", cwd=mirror, identity=identity
            )
        finally:
            with contextlib.suppress(GitError):
                _git("update-ref", "-d", private, cwd=mirror)
            with contextlib.suppress(GitError):
                if before:
                    _git("update-ref", tracking, before, cwd=mirror)
                else:
                    _git("update-ref", "-d", tracking, cwd=mirror)


def open_pull_request(
    mirror: Path,
    *,
    head: str,
    title: str,
    body: str,
    base: str,
    target: PrTarget = PrTarget(),
    identity: Identity | None = None,
) -> str:
    """Open a PR for branch ``head`` with the GitHub CLI from the mirror; return its URL.

    ``gh`` runs (via :func:`_gh`, so with :func:`_gh_env`'s pinned ``GH_CONFIG_DIR``) in the
    parent-owned mirror, whose only remote is the fork ``origin`` — so ``gh`` alone would never see
    a fork's parent. ``target`` (from :func:`resolve_pr_target`, which infers the parent via
    ``gh repo view --json isFork,parent`` or applies the manifest's ``pr_base_repo`` override) puts
    it back: against a parent the command is ``gh pr create --repo <HOST/OWNER/REPO> --head
    <fork-owner>:<branch>``. Within origin the head is the branch alone. The explicit repository
    slug pins gh to the selected host. ``base`` is a branch of the PR's
    target repo; the caller resolves it (see ``workflows/land.py``).

    **An org-owned fork takes the REST create path.** ``gh pr create --head <org>:<branch>`` is
    rejected by gh for an organization head (cli/cli#10093), so when ``target.owner_is_org`` the PR
    is created with ``gh api repos/<parent>/pulls`` (``head`` org-qualified), which the REST API
    accepts. User-owned forks and within-origin PRs keep ``gh pr create``.

    **An existing PR for the branch is success, not an error.** The create fails when a PR is
    already open for the head branch — which is exactly the follow-up ``land`` after a PR review fix
    (land is the sole pusher, so it re-runs against the same branch). The push already updated that
    PR's commits, so there is nothing more to open: resolve and return the existing PR's URL (on the
    same target repo, with the same head) rather than raising. Both create paths report this (``gh
    pr create`` stderr and the REST 422 both say "already exists"). Any other failure raises
    :class:`GitError` ``gh pr create failed (<rc>): <detail>`` (the PR body is not echoed).

    Every ``gh`` call runs as ``identity`` (the target_repo's profile, also against a parent).
    """
    try:
        if target.owner_is_org:
            return _create_pr_via_api(
                mirror,
                head=head,
                title=title,
                body=body,
                base=base,
                target=target,
                identity=identity,
            )
        return _gh(
            "pr",
            "create",
            *target.repo_args(),
            "--head",
            target.head(head),
            "--base",
            base,
            "--title",
            title,
            "--body",
            body,
            cwd=mirror,
            identity=identity,
            host=target.host,
        )
    except _GhFailed as exc:
        if "already exists" in exc.detail.lower():
            return _existing_pr_url(mirror, head, target=target, identity=identity)
        raise GitError(f"gh pr create failed ({exc.returncode}): {exc.detail}") from exc
    except GitError as exc:
        raise GitError(f"{exc}; cannot open a pull request") from exc


def _create_pr_via_api(
    mirror: Path,
    *,
    head: str,
    title: str,
    body: str,
    base: str,
    target: PrTarget,
    identity: Identity | None = None,
) -> str:
    """Create a PR against ``target.repo`` via the REST API and return its URL.

    The org-owned-fork path: the REST ``POST repos/{owner}/{repo}/pulls`` accepts an org-qualified
    ``head`` (``<org>:<branch>``) that ``gh pr create`` refuses. Runs through :func:`_gh`, so it
    inherits the pinned ``GH_CONFIG_DIR`` and the same ``_GhFailed`` handling (the REST 422 for a
    duplicate carries "already exists", so the caller's idempotent path still fires). ``.url`` of
    the created PR is returned (the REST field is ``html_url``).

    ``--hostname`` is REQUIRED and taken from the parent slug's host (``target.repo`` is
    ``HOST/OWNER/REPO``): unlike ``gh pr create``, ``gh api`` does NOT infer the GitHub Enterprise
    host from the mirror's git remote, defaulting to github.com (a 404 on an enterprise repo).
    """
    host, owner_repo = target.repo.split("/", 1)
    return _gh(
        "api",
        "--hostname",
        host,
        "--method",
        "POST",
        f"repos/{owner_repo}/pulls",
        "-f",
        f"title={title}",
        "-f",
        f"head={target.head(head)}",
        "-f",
        f"base={base}",
        "-f",
        f"body={body}",
        "-q",
        ".html_url",
        cwd=mirror,
        identity=identity,
        host=target.host,
    )


def _existing_pr_url(
    mirror: Path, head: str, *, target: PrTarget = PrTarget(), identity: Identity | None = None
) -> str:
    """The URL of the PR already open for branch ``head`` (``gh pr view`` in the mirror).

    Target-aware like :func:`open_pull_request`: against a parent it views
    ``<fork-owner>:<branch>`` with ``--repo <parent>``; otherwise the bare branch in origin.
    """
    return _gh(
        "pr",
        "view",
        target.head(head),
        *target.repo_args(),
        "--json",
        "url",
        "-q",
        ".url",
        cwd=mirror,
        identity=identity,
        host=target.host,
    )


@dataclass(frozen=True)
class PullRequestRef:
    """A PR resolved for follow-up: its number, head branch, and base branch."""

    number: int
    head_branch: str
    base_branch: str


def pull_request_ref(
    remote: str,
    pr_url: str,
    *,
    repos_dir: Path,
    locks_dir: Path,
    identity: Identity | None = None,
) -> PullRequestRef:
    """Resolve a PR's number + head/base branches via ``gh`` (run inside the repo's mirror).

    Check the URL and its host against both the repo and the profile before starting Git or gh.
    Fork owners may differ. A local remote has no GitHub host to compare.
    """
    import json as _json

    pr_url = pr_url.strip()
    host = pr_url_host(pr_url)
    repo_host = _github_host(remote)
    if (repo_host and host != repo_host) or (identity and host != identity.host):
        raise ValueError("pr_url must use the same GitHub host as target_repo")
    mirror = sync_mirror(remote, repos_dir=repos_dir, locks_dir=locks_dir, identity=identity)
    raw = _gh(
        "pr",
        "view",
        pr_url,
        "--json",
        "number,headRefName,baseRefName",
        cwd=mirror,
        identity=identity,
        host=host,
    )
    data = _json.loads(raw)
    return PullRequestRef(
        number=int(data["number"]),
        head_branch=str(data["headRefName"]),
        base_branch=str(data["baseRefName"]),
    )
