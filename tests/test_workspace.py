from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from centaur import config, workspace


@pytest.mark.parametrize(
    ("remote", "expected"),
    [
        ("github.com/acme/foo", "acme__foo"),
        ("https://github.com/acme/foo.git", "acme__foo"),
        ("git@github.com:acme/foo.git", "acme__foo"),
        ("foo", "foo"),
    ],
)
def test_repo_name_is_stable_and_safe(remote: str, expected: str) -> None:
    name = workspace.repo_name(remote)
    assert name == expected
    assert "/" not in name and ".." not in name


def _init_origin(path: Path, *, branches: tuple[str, ...] = ()) -> str:
    path.mkdir(parents=True)

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)

    run("init", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (path / "README.md").write_text("hi\n")
    run("add", "-A")
    run("commit", "-m", "init")
    for branch in branches:
        run("branch", branch)
    return str(path)


def test_sync_then_worktree_round_trip(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    repos = tmp_path / "repos"
    worktrees = tmp_path / "worktrees"
    locks = tmp_path / "locks"

    mirror = workspace.sync_mirror(remote, repos_dir=repos, locks_dir=locks)
    assert (mirror / ".git").is_dir()
    # Second sync fetches rather than reclones and does not raise.
    assert workspace.sync_mirror(remote, repos_dir=repos, locks_dir=locks) == mirror

    # Default: an ephemeral detached grounding checkout (no branch) off the current base.
    tree = workspace.create_worktree(
        remote,
        repos_dir=repos,
        worktrees_dir=worktrees,
        locks_dir=locks,
    )
    assert tree.branch == ""  # detached
    assert tree.head_sha  # the grounded commit is captured
    assert tree.path.is_dir()
    assert (tree.path / "README.md").read_text() == "hi\n"
    # The path is unique per call, so a second worktree does not collide.
    other = workspace.create_worktree(
        remote, repos_dir=repos, worktrees_dir=worktrees, locks_dir=locks
    )
    assert other.path != tree.path
    assert other.head_sha == tree.head_sha


def test_sync_mirror_fetches_and_verifies_a_non_default_base(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin", branches=("release/2.0",))
    repos = tmp_path / "repos"
    locks = tmp_path / "locks"

    mirror = workspace.sync_mirror(remote, repos_dir=repos, locks_dir=locks, base="release/2.0")
    assert workspace.remote_branch_exists(mirror, "release/2.0")
    # The requested base is fetched into the mirror so a worktree can branch off it.
    assert (
        subprocess.run(
            ["git", "rev-parse", "--verify", "origin/release/2.0"],
            cwd=mirror,
            capture_output=True,
        ).returncode
        == 0
    )


def test_sync_mirror_rejects_a_colliding_mirror_for_a_different_remote(tmp_path: Path) -> None:
    # Two distinct remotes whose last two path segments match collapse to the same repo_name()
    # mirror directory (acme__brain). The second must be refused, not silently served the first
    # repo's contents.
    first = _init_origin(tmp_path / "hostA" / "acme" / "brain")
    second = _init_origin(tmp_path / "hostB" / "acme" / "brain")
    repos = tmp_path / "repos"
    locks = tmp_path / "locks"
    assert workspace.repo_name(first) == workspace.repo_name(second)
    workspace.sync_mirror(first, repos_dir=repos, locks_dir=locks)
    with pytest.raises(workspace.GitError, match="different remote"):
        workspace.sync_mirror(second, repos_dir=repos, locks_dir=locks)
    # The same remote (including an equivalent .git-suffixed form) still reuses its mirror.
    assert workspace.sync_mirror(first + ".git", repos_dir=repos, locks_dir=locks).name == (
        workspace.repo_name(first)
    )


def test_sync_mirror_rejects_a_missing_base(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    with pytest.raises(workspace.GitError, match="does not exist"):
        workspace.sync_mirror(
            remote,
            repos_dir=tmp_path / "repos",
            locks_dir=tmp_path / "locks",
            base="nope",
        )


def test_create_worktree_branches_off_a_named_base(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin", branches=("release/2.0",))
    # Put a distinguishing commit on release/2.0 so we can tell which branch the worktree came from.
    origin = tmp_path / "origin"
    subprocess.run(["git", "checkout", "release/2.0"], cwd=origin, check=True, capture_output=True)
    (origin / "RELEASE.md").write_text("2.0\n")
    subprocess.run(["git", "add", "-A"], cwd=origin, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "release marker"], cwd=origin, check=True, capture_output=True
    )
    subprocess.run(["git", "checkout", "main"], cwd=origin, check=True, capture_output=True)

    tree = workspace.create_worktree(
        remote,
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
        base="release/2.0",
    )
    # Grounded off the named base (detached), so its marker file is present.
    assert tree.branch == ""
    assert (tree.path / "RELEASE.md").read_text() == "2.0\n"


def test_remote_default_branch_reads_head_symref_without_cloning(tmp_path: Path) -> None:
    # A bare origin initialised on `trunk`: ls-remote --symref must report it, with no local clone.
    origin = tmp_path / "origin"
    origin.mkdir()

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=origin, check=True, capture_output=True)

    run("init", "-b", "trunk")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (origin / "README.md").write_text("hi\n")
    run("add", "-A")
    run("commit", "-m", "init")

    assert workspace.remote_default_branch(str(origin)) == "trunk"
    # No mirror/clone was created under tmp_path by resolving the default branch.
    assert not (tmp_path / "repos").exists()


def test_remote_default_branch_falls_back_to_main_on_error(tmp_path: Path) -> None:
    assert workspace.remote_default_branch(str(tmp_path / "does-not-exist")) == "main"


def test_git_timeout_maps_to_giterror(monkeypatch: pytest.MonkeyPatch) -> None:
    # subprocess.run raising TimeoutExpired (it kills the child) becomes a GitError, never a hang.
    import subprocess as _sp

    def fake_run(*_a: object, **_kw: object) -> object:
        raise _sp.TimeoutExpired(cmd="git ls-remote", timeout=20.0)

    monkeypatch.setattr(_sp, "run", fake_run)
    with pytest.raises(workspace.GitError, match="timed out"):
        workspace._git("ls-remote", "git@github.com:acme/stalls.git", timeout=20.0)


def test_each_worktree_is_ephemeral_and_unique(tmp_path: Path) -> None:
    # Every call yields a fresh, uniquely-pathed worktree (uuid), so concurrent runs never collide.
    remote = _init_origin(tmp_path / "origin")
    kwargs = dict(
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
    )
    first = workspace.create_worktree(remote, **kwargs)  # type: ignore[arg-type]
    second = workspace.create_worktree(remote, **kwargs)  # type: ignore[arg-type]
    assert first.path != second.path
    assert first.path.is_dir() and second.path.is_dir()


def test_fresh_worktree_always_sees_the_latest_base(tmp_path: Path) -> None:
    # The staleness bug (a newly added AGENTS.md went unseen): each ephemeral worktree is created
    # off the freshly-fetched base, so a commit landed since a prior worktree is always picked up.
    origin_path = tmp_path / "origin"
    remote = _init_origin(origin_path)
    kwargs = dict(
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
    )
    first = workspace.create_worktree(remote, **kwargs)  # type: ignore[arg-type]
    assert not (first.path / "AGENTS.md").exists()

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=origin_path, check=True, capture_output=True)

    (origin_path / "AGENTS.md").write_text("guidance\n")
    run("add", "-A")
    run("commit", "-m", "Add AGENTS.md")

    second = workspace.create_worktree(remote, **kwargs)  # type: ignore[arg-type]
    assert (second.path / "AGENTS.md").read_text() == "guidance\n"
    assert second.head_sha != first.head_sha  # grounded on the newer commit


def _assert_isolated(tree: workspace.Worktree) -> None:
    git_dir = tree.path / ".git"
    assert git_dir.is_dir() and not git_dir.is_symlink(), "an isolated clone, not a gitfile"
    assert (git_dir / "objects").is_dir()
    assert not (git_dir / "objects" / "info" / "alternates").exists()
    assert not (git_dir / "commondir").exists()
    for obj in (git_dir / "objects").rglob("*"):
        if obj.is_file():
            assert obj.stat().st_nlink == 1, f"{obj} is hardlinked to the mirror"
    admin = tree.mirror / ".git" / "worktrees"
    assert not admin.exists() or not any(admin.iterdir()), "no linked-worktree admin entry"


def test_worktree_is_removable_and_the_mirror_serves_a_later_checkout(tmp_path: Path) -> None:
    # remove_worktree deletes the detached clone's directory and the mirror still serves a later
    # checkout.
    remote = _init_origin(tmp_path / "origin")
    kwargs = dict(
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
    )
    tree = workspace.create_worktree(remote, **kwargs)  # type: ignore[arg-type]
    assert (tree.path / "README.md").is_file()
    _assert_isolated(tree)

    workspace.remove_worktree(tree)
    assert not tree.path.exists()
    later = workspace.create_worktree(remote, **kwargs)  # type: ignore[arg-type]
    assert (later.path / "README.md").read_text() == "hi\n"
    _assert_isolated(later)


def test_detached_grounding_worktrees_are_isolated_clones(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    kwargs = dict(
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
    )
    first = workspace.create_worktree(remote, **kwargs)  # type: ignore[arg-type]
    second = workspace.create_worktree(remote, **kwargs)  # type: ignore[arg-type]
    assert first.path != second.path
    for tree in (first, second):
        assert tree.branch == ""
        _assert_isolated(tree)
        # Real git works in the checkout on its own store, at the grounded commit.
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=tree.path, check=True, capture_output=True, text=True
        ).stdout.strip()
        assert sha == tree.head_sha


def test_remove_worktree_swallows_errors(tmp_path: Path) -> None:
    # Best-effort teardown: a missing directory is not an error.
    remote = _init_origin(tmp_path / "origin")
    tree = workspace.create_worktree(
        remote,
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
    )
    workspace.remove_worktree(tree)
    workspace.remove_worktree(tree)
    assert not tree.path.exists()


class _GhRecorder:
    """A stubbed ``subprocess.run`` recording every gh invocation and its cwd."""

    def __init__(
        self,
        *,
        create_returncode: int,
        stdout: str = "",
        stderr: str = "",
        view_stdout: str = "https://github.com/acme/foo/pull/13\n",
    ) -> None:
        self.create_returncode = create_returncode
        self.stdout = stdout
        self.stderr = stderr
        self.view_stdout = view_stdout
        self.calls: list[tuple[list[str], Path | str | None]] = []
        # The ``env=`` each gh subprocess received (None = inherited, i.e. not pinned).
        self.envs: list[dict[str, str] | None] = []

    def __call__(
        self, cmd: list[str], *_a: object, **kw: object
    ) -> subprocess.CompletedProcess[str]:
        cwd = kw.get("cwd")
        self.calls.append((list(cmd), cwd))  # type: ignore[arg-type]
        self.envs.append(kw.get("env"))  # type: ignore[arg-type]
        if "view" in cmd:
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=self.view_stdout, stderr=""
            )
        if self.create_returncode != 0:
            raise subprocess.CalledProcessError(
                self.create_returncode, cmd, output=self.stdout, stderr=self.stderr
            )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=self.stdout, stderr="")


def _flag_value(cmd: list[str], flag: str) -> str:
    assert flag in cmd, f"{flag} missing from {cmd}"
    return cmd[cmd.index(flag) + 1]


def test_open_pull_request_returns_new_pr_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _GhRecorder(create_returncode=0, stdout="https://github.com/acme/foo/pull/7\n")
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace.open_pull_request(tmp_path, head="task-1", title="t", body="b", base="main")
    assert url == "https://github.com/acme/foo/pull/7"
    # The PR is opened from the mirror (cwd) with an explicit --head (the session's remote no
    # longer names GitHub).
    create = [(c, cwd) for c, cwd in gh.calls if c[:3] == ["gh", "pr", "create"]]
    assert len(create) == 1
    cmd, cwd = create[0]
    assert _flag_value(cmd, "--head") == "task-1"
    assert _flag_value(cmd, "--base") == "main"
    assert Path(str(cwd)) == tmp_path


def test_open_pull_request_treats_existing_pr_as_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # gh pr create fails when a PR is already open for the branch (the follow-up land after a PR
    # review fix). That is success: resolve the existing PR's URL via `gh pr view <branch>` from the
    # mirror, so land can proceed to tear the session down.
    gh = _GhRecorder(
        create_returncode=1,
        stderr="a pull request for branch task-1 into branch main already exists: .../pull/13",
    )
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace.open_pull_request(tmp_path, head="task-1", title="t", body="b", base="main")
    assert url == "https://github.com/acme/foo/pull/13"
    view = [(c, cwd) for c, cwd in gh.calls if c[:3] == ["gh", "pr", "view"]]
    assert len(view) == 1
    cmd, cwd = view[0]
    assert cmd[3] == "task-1"
    assert Path(str(cwd)) == tmp_path


def test_existing_pr_url_views_the_named_branch_from_the_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _GhRecorder(create_returncode=0)
    monkeypatch.setattr(subprocess, "run", gh)
    assert workspace._existing_pr_url(tmp_path, "task-1") == "https://github.com/acme/foo/pull/13"
    cmd, cwd = gh.calls[0]
    assert cmd[:4] == ["gh", "pr", "view", "task-1"]
    assert Path(str(cwd)) == tmp_path


def test_open_pull_request_reraises_other_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _GhRecorder(create_returncode=1, stderr="fatal: some other gh failure")
    monkeypatch.setattr(subprocess, "run", gh)
    with pytest.raises(workspace.GitError, match="gh pr create failed"):
        workspace.open_pull_request(tmp_path, head="task-1", title="t", body="b", base="main")


# --- fork inference -> upstream PRs + gh auth env -------------------------------------------------

FORK = "git@github.com:forker/foo.git"
ORIGIN = workspace.PrTarget(origin_repo="github.com/forker/foo")
PARENT_SLUG = "github.com/upstream-org/foo"
PARENT_REMOTE = "git@github.com:upstream-org/foo.git"
OVERRIDE = "git@github.com:other-org/foo.git"
OVERRIDE_SLUG = "github.com/other-org/foo"
FORK_VIEW = json.dumps(
    {"isFork": True, "parent": {"owner": {"login": "upstream-org"}, "name": "foo"}}
)
ORG_FORK_VIEW = json.dumps(
    {
        "isFork": True,
        "parent": {"owner": {"login": "upstream-org"}, "name": "foo"},
        "isInOrganization": True,
    }
)
NON_FORK_VIEW = json.dumps({"isFork": False, "parent": None})


class _ForkGh:
    """A stubbed ``subprocess.run`` for gh that tells ``gh repo view`` apart from ``gh pr view`` /
    ``gh pr create``, recording every argv, cwd and ``env=``."""

    def __init__(
        self,
        *,
        repo_view: str = FORK_VIEW,
        repo_view_returncode: int = 0,
        create_returncode: int = 0,
        create_stdout: str = "https://github.com/upstream-org/foo/pull/9\n",
        create_stderr: str = "",
        pr_view_stdout: str = "https://github.com/upstream-org/foo/pull/21\n",
        api_returncode: int = 0,
        api_stdout: str = "https://github.com/upstream-org/foo/pull/9\n",
        api_stderr: str = "",
    ) -> None:
        self.repo_view = repo_view
        self.repo_view_returncode = repo_view_returncode
        self.create_returncode = create_returncode
        self.create_stdout = create_stdout
        self.create_stderr = create_stderr
        self.pr_view_stdout = pr_view_stdout
        self.api_returncode = api_returncode
        self.api_stdout = api_stdout
        self.api_stderr = api_stderr
        self.calls: list[tuple[list[str], Path | str | None]] = []
        self.envs: list[dict[str, str] | None] = []

    def cmds(self, *prefix: str) -> list[list[str]]:
        return [c for c, _ in self.calls if c[: len(prefix)] == list(prefix)]

    def __call__(
        self, cmd: list[str], *_a: object, **kw: object
    ) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["ssh", "-G"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"hostname {cmd[-1]}\n")
        self.calls.append((list(cmd), kw.get("cwd")))  # type: ignore[arg-type]
        self.envs.append(kw.get("env"))  # type: ignore[arg-type]
        if cmd[:3] == ["gh", "repo", "view"]:
            if self.repo_view_returncode != 0:
                raise subprocess.CalledProcessError(
                    self.repo_view_returncode, cmd, output="", stderr="HTTP 404: Not Found"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout=self.repo_view, stderr="")
        if cmd[:3] == ["gh", "pr", "view"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=self.pr_view_stdout, stderr="")
        if cmd[:3] == ["gh", "pr", "create"]:
            if self.create_returncode != 0:
                raise subprocess.CalledProcessError(
                    self.create_returncode,
                    cmd,
                    output=self.create_stdout,
                    stderr=self.create_stderr,
                )
            return subprocess.CompletedProcess(cmd, 0, stdout=self.create_stdout, stderr="")
        if cmd[:2] == ["gh", "api"]:
            if self.api_returncode != 0:
                raise subprocess.CalledProcessError(
                    self.api_returncode, cmd, output=self.api_stdout, stderr=self.api_stderr
                )
            return subprocess.CompletedProcess(cmd, 0, stdout=self.api_stdout, stderr="")
        raise AssertionError(f"unexpected gh invocation: {cmd}")


def _fork_target() -> workspace.PrTarget:
    return workspace.PrTarget(repo=PARENT_SLUG, owner="forker", parent_remote=PARENT_REMOTE)


def _org_fork_target() -> workspace.PrTarget:
    return workspace.PrTarget(
        repo=PARENT_SLUG, owner="forker-org", parent_remote=PARENT_REMOTE, owner_is_org=True
    )


@pytest.fixture
def redirected_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A service-manager environment: XDG_CONFIG_HOME points at an EMPTY dir (no gh hosts there),
    HOME is a known dir, and no GH_CONFIG_DIR is set. Returns the expected pinned gh config dir."""
    home = tmp_path / "home"
    (home / ".config" / "gh").mkdir(parents=True)
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.delenv("GH_CONFIG_DIR", raising=False)
    return home / ".config" / "gh"


@pytest.mark.parametrize(
    "url",
    [
        "git@github.com:upstream-org/foo.git",
        "git@github.com:upstream-org/foo",
        "https://github.com/upstream-org/foo.git",
        "https://github.com/upstream-org/foo",
        "ssh://git@github.com/upstream-org/foo.git",
        "github.com/upstream-org/foo",
    ],
)
def test_gh_repo_slug_parses_clone_url_shapes(url: str) -> None:
    assert workspace.gh_repo_slug(url) == PARENT_SLUG
    # Distinct from repo_name's sanitized directory key, which cannot feed `gh --repo`.
    assert workspace.repo_name(url) == "upstream-org__foo"


def test_gh_repo_slug_keeps_a_non_github_host_and_rejects_a_short_name() -> None:
    assert (
        workspace.gh_repo_slug("git@git.example.com:team/proj.git") == "git.example.com/team/proj"
    )
    with pytest.raises(workspace.GitError):
        workspace.gh_repo_slug("foo")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        # An explicit SSH port is an authority separator, not the scp host:path colon: it must be
        # dropped, not treated as a path segment (which would reject the URL). Intake canonicalizes
        # a ported clone URL to ssh:// form, so this shape reaches resolve_pr_target.
        ("ssh://git@github.com:2222/upstream-org/foo.git", "github.com/upstream-org/foo"),
        (
            "git+ssh://git@git.example.com:22/team/proj.git",
            "git.example.com/team/proj",
        ),
        (
            "ssh://github.com/upstream-org/foo",
            "github.com/upstream-org/foo",
        ),  # scheme, no user/port
    ],
)
def test_gh_repo_slug_handles_explicit_ssh_ports(url: str, expected: str) -> None:
    assert workspace.gh_repo_slug(url) == expected


def test_pr_target_default_is_within_origin() -> None:
    target = workspace.PrTarget()
    assert target.repo == ""
    assert target.head("task-1") == "task-1"
    assert tuple(target.repo_args()) == ()


def test_pr_target_fork_builds_cross_fork_head_and_repo_args() -> None:
    target = _fork_target()
    assert target.head("task-1") == "forker:task-1"
    assert tuple(target.repo_args()) == ("--repo", PARENT_SLUG)


def test_resolve_pr_target_infers_the_fork_parent_via_gh_repo_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = _ForkGh()
    monkeypatch.setattr(subprocess, "run", gh)
    target = workspace.resolve_pr_target(FORK)
    assert target.repo == PARENT_SLUG
    assert target.head("task-1") == "forker:task-1"
    assert tuple(target.repo_args()) == ("--repo", PARENT_SLUG)
    assert workspace.repo_name(target.parent_remote) == "upstream-org__foo"
    assert target.owner_is_org is False  # FORK_VIEW has no isInOrganization
    views = gh.cmds("gh", "repo", "view")
    assert views == [
        ["gh", "repo", "view", "github.com/forker/foo", "--json", "isFork,parent,isInOrganization"]
    ]


def test_resolve_pr_target_marks_an_org_owned_fork(monkeypatch: pytest.MonkeyPatch) -> None:
    gh = _ForkGh(repo_view=ORG_FORK_VIEW)
    monkeypatch.setattr(subprocess, "run", gh)
    target = workspace.resolve_pr_target(FORK)
    assert target.repo == PARENT_SLUG
    assert target.head("task-1") == "forker:task-1"
    assert target.owner_is_org is True


@pytest.mark.parametrize(
    ("repo_view", "returncode"),
    [
        (NON_FORK_VIEW, 0),  # not a fork
        (FORK_VIEW, 1),  # gh error (no auth, 404, ...)
        ("not json {", 0),  # garbage output
        (json.dumps({"isFork": True, "parent": None}), 0),  # fork with no resolvable parent
        (json.dumps({"isFork": True, "parent": {"name": "foo"}}), 0),  # parent without owner
    ],
)
def test_resolve_pr_target_falls_back_to_within_origin_and_never_raises(
    monkeypatch: pytest.MonkeyPatch, repo_view: str, returncode: int
) -> None:
    gh = _ForkGh(repo_view=repo_view, repo_view_returncode=returncode)
    monkeypatch.setattr(subprocess, "run", gh)
    target = workspace.resolve_pr_target(FORK)
    assert target == ORIGIN
    assert target.head("task-1") == "task-1"
    assert tuple(target.repo_args()) == ("--repo", "github.com/forker/foo")


def test_resolve_pr_target_gh_missing_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_gh(*_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("gh")

    monkeypatch.setattr(subprocess, "run", no_gh)
    assert workspace.resolve_pr_target(FORK) == ORIGIN


def test_resolve_pr_target_origin_override_stays_on_origin_without_gh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = _ForkGh()
    monkeypatch.setattr(subprocess, "run", gh)
    assert workspace.PR_BASE_ORIGIN == "origin"
    target = workspace.resolve_pr_target(FORK, override=workspace.PR_BASE_ORIGIN)
    assert target == ORIGIN
    assert gh.calls == []


def test_resolve_pr_target_clone_url_override_forces_that_base_without_gh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = _ForkGh()
    monkeypatch.setattr(subprocess, "run", gh)
    target = workspace.resolve_pr_target(FORK, override=OVERRIDE)
    assert target.repo == OVERRIDE_SLUG
    assert target.head("task-1") == "forker:task-1"
    assert tuple(target.repo_args()) == ("--repo", OVERRIDE_SLUG)
    assert target.parent_remote == OVERRIDE
    assert target.owner_is_org is False
    # No fork inference, but one gh repo view probes whether the fork owner is an org.
    assert gh.cmds("gh", "pr", "create") == []
    assert gh.cmds("gh", "repo", "view") == [
        ["gh", "repo", "view", "github.com/forker/foo", "--json", "isInOrganization"]
    ]


def test_resolve_pr_target_clone_url_override_marks_org_fork(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = _ForkGh(repo_view=json.dumps({"isInOrganization": True}))
    monkeypatch.setattr(subprocess, "run", gh)
    target = workspace.resolve_pr_target(FORK, override=OVERRIDE)
    assert target.repo == OVERRIDE_SLUG
    assert target.owner_is_org is True


def test_resolve_pr_target_override_naming_the_target_itself_is_within_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh = _ForkGh()
    monkeypatch.setattr(subprocess, "run", gh)
    target = workspace.resolve_pr_target(FORK, override="https://github.com/forker/foo")
    assert target == ORIGIN
    assert gh.calls == []


@pytest.mark.parametrize("owner", ["forker", "parent"])
def test_override_cannot_change_hosts_even_for_the_same_repo_key(
    monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    with pytest.raises(ValueError, match="pr_base_repo"):
        workspace.resolve_pr_target(
            "https://first.invalid/forker/repo",
            override=f"https://other.invalid/{owner}/repo",
            identity=_token_identity("first.invalid", "first.invalid"),
        )
    assert not calls


def test_ssh_fork_and_base_aliases_pin_gh_to_the_real_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _TokenForkGh(repo_view=ORG_FORK_VIEW)
    monkeypatch.setattr(subprocess, "run", gh)
    aliases = {"work": "GHES.invalid", "base": "ghes.invalid"}
    monkeypatch.setattr(workspace, "_ssh_hostname", aliases.__getitem__)
    identity = _token_identity("ghes.invalid/fork", "ghes.invalid")
    fork = "ssh://git@work:2222/fork/repo.git"
    target = workspace.resolve_pr_target(fork, override="git@base:org/repo", identity=identity)
    assert target.repo == "ghes.invalid/org/repo"
    assert target.owner_is_org
    workspace.open_pull_request(
        tmp_path, head="task", title="t", body="b", base="main", target=target, identity=identity
    )
    assert gh.cmds("gh", "repo", "view")[0][3] == "ghes.invalid/fork/repo"
    assert _flag_value(gh.cmds("gh", "api")[0], "--hostname") == "ghes.invalid"
    for env in gh.envs:
        assert env is not None and env["GH_ENTERPRISE_TOKEN"] == _PROFILE_TOKEN
    origin = workspace.resolve_pr_target(fork, override="origin", identity=identity)
    assert origin.repo_args() == ("--repo", "ghes.invalid/fork/repo")
    assert origin.head("task") == "task"


def test_gh_env_pins_gh_config_dir_under_a_redirected_xdg_config_home(
    redirected_xdg: Path,
) -> None:
    env = workspace._gh_env()
    assert env["GH_CONFIG_DIR"] == str(redirected_xdg)
    # A copy of the process env, not a replacement of it.
    assert env["PATH"] == os.environ["PATH"]
    assert env is not os.environ


def test_gh_env_honours_a_preset_gh_config_dir(
    tmp_path: Path, redirected_xdg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preset = tmp_path / "operator-gh"
    monkeypatch.setenv("GH_CONFIG_DIR", str(preset))
    assert workspace._gh_env()["GH_CONFIG_DIR"] == str(preset)


def test_every_gh_call_runs_with_the_pinned_env(
    tmp_path: Path, redirected_xdg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # _gh, gh repo view (fork detection), gh pr create and the already-exists gh pr view: every
    # one must carry env=_gh_env().
    gh = _ForkGh(create_returncode=1, create_stderr="a pull request ... already exists")
    monkeypatch.setattr(subprocess, "run", gh)
    workspace._gh("pr", "view", "task-1", cwd=tmp_path)
    target = workspace.resolve_pr_target(FORK)
    workspace.open_pull_request(
        tmp_path, head="task-1", title="t", body="b", base="main", target=target
    )
    kinds = {tuple(c[:3]) for c, _ in gh.calls}
    assert {("gh", "repo", "view"), ("gh", "pr", "create"), ("gh", "pr", "view")} <= kinds
    assert len(gh.envs) == 4
    for (cmd, _), env in zip(gh.calls, gh.envs, strict=True):
        assert env is not None, f"{cmd} must run with env=_gh_env(), not the inherited env"
        assert env["GH_CONFIG_DIR"] == str(redirected_xdg)


def test_open_pull_request_default_target_is_exactly_todays_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _ForkGh(create_stdout="https://github.com/forker/foo/pull/7\n")
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace.open_pull_request(
        tmp_path, head="task-1", title="t", body="b", base="main", target=workspace.PrTarget()
    )
    assert url == "https://github.com/forker/foo/pull/7"
    cmd, cwd = gh.calls[0]
    assert cmd == [
        "gh",
        "pr",
        "create",
        "--head",
        "task-1",
        "--base",
        "main",
        "--title",
        "t",
        "--body",
        "b",
    ]
    assert Path(str(cwd)) == tmp_path
    assert gh.cmds("gh", "repo", "view") == []  # open_pull_request never detects on its own


def test_open_pull_request_fork_target_opens_against_the_parent_cross_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _ForkGh()
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace.open_pull_request(
        tmp_path, head="task-1", title="t", body="b", base="develop", target=_fork_target()
    )
    assert url == "https://github.com/upstream-org/foo/pull/9"
    create = gh.cmds("gh", "pr", "create")
    assert len(create) == 1
    cmd = create[0]
    assert _flag_value(cmd, "--repo") == PARENT_SLUG
    assert _flag_value(cmd, "--head") == "forker:task-1"
    assert _flag_value(cmd, "--base") == "develop"
    assert _flag_value(cmd, "--title") == "t"
    assert _flag_value(cmd, "--body") == "b"
    assert gh.cmds("gh", "api") == []  # a user fork uses gh pr create, not the REST path


def test_open_pull_request_org_fork_creates_via_rest_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # gh pr create --head <org>:<branch> is rejected by gh (cli/cli#10093), so an org-owned fork
    # creates via the REST API, which accepts an org-qualified head.
    gh = _ForkGh(api_stdout="https://github.com/upstream-org/foo/pull/42\n")
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace.open_pull_request(
        tmp_path, head="task-1", title="t", body="b", base="develop", target=_org_fork_target()
    )
    assert url == "https://github.com/upstream-org/foo/pull/42"
    assert gh.cmds("gh", "pr", "create") == []  # never the rejected CLI head path
    api = gh.cmds("gh", "api")
    assert len(api) == 1
    cmd = api[0]
    # --hostname is required: gh api does not infer the enterprise host from the mirror remote.
    assert _flag_value(cmd, "--hostname") == "github.com"
    assert "repos/upstream-org/foo/pulls" in cmd
    # -f flags carry title/head/base/body; the head is org-qualified.
    assert "head=forker-org:task-1" in cmd
    assert "base=develop" in cmd
    assert "title=t" in cmd


def test_open_pull_request_org_fork_existing_pr_resolves_the_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The REST 422 for a duplicate carries "already exists", so the idempotent path still fires.
    gh = _ForkGh(
        api_returncode=1,
        api_stderr="Validation Failed: A pull request already exists for forker-org:task-1.",
        pr_view_stdout="https://github.com/upstream-org/foo/pull/42\n",
    )
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace.open_pull_request(
        tmp_path, head="task-1", title="t", body="b", base="develop", target=_org_fork_target()
    )
    assert url == "https://github.com/upstream-org/foo/pull/42"
    # Resolution uses the target-aware pr view (owner:branch on --repo <parent>).
    view = gh.cmds("gh", "pr", "view")
    assert len(view) == 1
    assert _flag_value(view[0], "--repo") == PARENT_SLUG


def test_open_pull_request_failure_keeps_the_gh_pr_create_wording_without_the_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _GhRecorder(create_returncode=4, stderr="fatal: some other gh failure")
    monkeypatch.setattr(subprocess, "run", gh)
    secret_body = "PR-BODY-SENTINEL with a long description"
    with pytest.raises(workspace.GitError) as excinfo:
        workspace.open_pull_request(
            tmp_path, head="task-1", title="t", body=secret_body, base="main"
        )
    message = str(excinfo.value)
    assert message.startswith("gh pr create failed (4)")
    assert "some other gh failure" in message
    assert secret_body not in message


def test_open_pull_request_fork_failure_keeps_the_wording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _ForkGh(create_returncode=1, create_stderr="GraphQL: head sha can't be blank")
    monkeypatch.setattr(subprocess, "run", gh)
    with pytest.raises(workspace.GitError, match=r"^gh pr create failed \(1\)"):
        workspace.open_pull_request(
            tmp_path, head="task-1", title="t", body="b", base="main", target=_fork_target()
        )


def test_open_pull_request_existing_fork_pr_resolves_the_parent_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _ForkGh(
        create_returncode=1,
        create_stderr="a pull request for branch forker:task-1 into branch main already exists",
    )
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace.open_pull_request(
        tmp_path, head="task-1", title="t", body="b", base="main", target=_fork_target()
    )
    assert url == "https://github.com/upstream-org/foo/pull/21"
    view = gh.cmds("gh", "pr", "view")
    assert len(view) == 1
    assert view[0][3] == "forker:task-1"
    assert _flag_value(view[0], "--repo") == PARENT_SLUG


def test_existing_pr_url_fork_mode_uses_repo_and_owner_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _ForkGh(pr_view_stdout="https://github.com/upstream-org/foo/pull/5\n")
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace._existing_pr_url(tmp_path, "task-1", target=_fork_target())
    assert url == "https://github.com/upstream-org/foo/pull/5"
    cmd, cwd = gh.calls[0]
    assert cmd[:4] == ["gh", "pr", "view", "forker:task-1"]
    assert _flag_value(cmd, "--repo") == PARENT_SLUG
    assert Path(str(cwd)) == tmp_path


def test_existing_pr_url_origin_mode_is_a_bare_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _ForkGh(pr_view_stdout="https://github.com/forker/foo/pull/13\n")
    monkeypatch.setattr(subprocess, "run", gh)
    url = workspace._existing_pr_url(tmp_path, "task-1", target=workspace.PrTarget())
    assert url == "https://github.com/forker/foo/pull/13"
    cmd, _ = gh.calls[0]
    assert cmd[:4] == ["gh", "pr", "view", "task-1"]
    assert "--repo" not in cmd


@pytest.fixture
def host_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The host operator's identity in GLOBAL git config (the session's local config is templated
    by the scrub, so attribution must come from the host layer — which the parent keeps honouring).
    """
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(var, raising=False)
    gitconfig = tmp_path / "host.gitconfig"
    gitconfig.write_text("[user]\n\tname = Operator Person\n\temail = operator@example.com\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    return gitconfig


def _session(tmp_path: Path) -> workspace.Worktree:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(
        remote,
        "task-5",
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        gitdirs_dir=tmp_path / "gitdirs",
        locks_dir=tmp_path / "locks",
        state_db=tmp_path / "state" / "state.db",
    )
    return session.worktree


def _log_field(repo: Path, fmt: str) -> str:
    return subprocess.run(
        ["git", "log", "-1", f"--format={fmt}"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_commit_all_with_body_sets_subject_body_and_host_author(
    tmp_path: Path, host_identity: Path
) -> None:
    wt = _session(tmp_path)
    (wt.path / "widget.py").write_text("x = 1\n")

    workspace.commit_all(wt, "feat: add widget", body="Added the widget module.")

    assert _log_field(wt.path, "%s") == "feat: add widget"
    assert _log_field(wt.path, "%b") == "Added the widget module."
    # Authored by the host operator identity, not a centaur identity.
    assert _log_field(wt.path, "%an") == "Operator Person"
    assert _log_field(wt.path, "%ae") == "operator@example.com"


def test_commit_all_if_changed_without_body_is_title_only(
    tmp_path: Path, host_identity: Path
) -> None:
    wt = _session(tmp_path)
    assert workspace.worktree_has_changes(wt) is False
    assert workspace.commit_all_if_changed(wt, "noop") is False
    (wt.path / "widget.py").write_text("x = 1\n")
    assert workspace.worktree_has_changes(wt) is True

    assert workspace.commit_all_if_changed(wt, "feat: add widget") is True

    assert _log_field(wt.path, "%s") == "feat: add widget"
    assert _log_field(wt.path, "%b") == ""
    assert _log_field(wt.path, "%ae") == "operator@example.com"
    assert workspace.session_head_sha(wt) == _log_field(wt.path, "%H")


def test_commit_all_if_changed_passes_the_body(tmp_path: Path, host_identity: Path) -> None:
    wt = _session(tmp_path)
    (wt.path / "widget.py").write_text("x = 1\n")
    assert workspace.commit_all_if_changed(wt, "feat: add widget", body="the summary")
    assert _log_field(wt.path, "%b") == "the summary"


def test_commit_all_leaves_author_committer_and_signing_to_the_host(
    tmp_path: Path, host_identity: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _session(tmp_path)
    (wt.path / "widget.py").write_text("x = 1\n")

    calls: list[tuple[list[str], dict[str, str] | None]] = []
    real_run = subprocess.run

    def spy(cmd: list[str], *args: object, **kwargs: object) -> object:
        env = kwargs.get("env")
        calls.append((list(cmd), None if env is None else dict(env)))  # type: ignore[call-overload]
        return real_run(cmd, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(workspace.subprocess, "run", spy)
    workspace.commit_all(wt, "feat: add widget", body="summary")
    monkeypatch.setattr(workspace.subprocess, "run", real_run)

    # Author AND committer are the host operator (host global config), not centaur.
    assert _log_field(wt.path, "%an") == "Operator Person"
    assert _log_field(wt.path, "%ae") == "operator@example.com"
    assert _log_field(wt.path, "%cn") == "Operator Person"
    assert _log_field(wt.path, "%ce") == "operator@example.com"

    commit_calls = [(cmd, env) for cmd, env in calls if "commit" in cmd]
    assert commit_calls, "commit_all must run git commit"
    for cmd, env in commit_calls:
        joined = " ".join(cmd)
        assert "commit.gpgsign" not in joined
        assert "user.signingkey" not in joined
        assert "--no-gpg-sign" not in cmd
        # Hardened invocation: hooks and fsmonitor off for a session repo.
        assert "core.hooksPath=/dev/null" in joined
        assert "core.fsmonitor=false" in joined
        # No author/committer override; host global config stays reachable.
        for var in (
            "GIT_AUTHOR_NAME",
            "GIT_AUTHOR_EMAIL",
            "GIT_COMMITTER_NAME",
            "GIT_COMMITTER_EMAIL",
        ):
            assert env is None or var not in env
        assert env is None or env.get("GIT_CONFIG_GLOBAL") == str(host_identity)


# --- context repos: reference resolution + shallow read-only clones ------------------------------


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("github.com/acme/brain", "git@github.com:acme/brain.git"),
        ("github.com/acme/brain.git", "git@github.com:acme/brain.git"),
        ("git.example.com/team/sub-repo", "git@git.example.com:team/sub-repo.git"),
    ],
)
def test_context_remote_maps_a_bare_reference_to_ssh(ref: str, expected: str) -> None:
    assert workspace.context_remote(ref) == expected


@pytest.mark.parametrize(
    "ref",
    [
        "https://github.com/acme/brain.git",
        "ssh://git@github.com/acme/brain.git",
        "file:///srv/git/brain",
        "git@github.com:acme/brain.git",
        "/srv/git/brain",
    ],
)
def test_context_remote_passes_a_full_clone_url_through(ref: str) -> None:
    assert workspace.context_remote(ref) == ref


@pytest.mark.parametrize("ref", ["", "   ", "brain", "acme/brain", "github.com/acme"])
def test_context_remote_rejects_a_malformed_reference(ref: str) -> None:
    with pytest.raises(ValueError):
        workspace.context_remote(ref)


def test_shallow_worktree_is_a_detached_depth_one_isolated_clone(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    remote = _init_origin(origin)

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=origin, check=True, capture_output=True)

    for n in range(3):
        (origin / f"f{n}.txt").write_text(f"{n}\n")
        run("add", "-A")
        run("commit", "-m", f"commit {n}")
    origin_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=origin, check=True, capture_output=True, text=True
    ).stdout.strip()

    tree = workspace.create_worktree(
        remote,
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
        shallow=True,
    )
    assert tree.branch == ""
    assert tree.head_sha == origin_head
    assert (tree.path / "f2.txt").read_text() == "2\n"
    _assert_isolated(tree)

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], cwd=tree.path, check=True, capture_output=True, text=True
        ).stdout.strip()

    assert git("rev-parse", "HEAD") == origin_head
    assert git("rev-list", "--count", "HEAD") == "1"
    assert git("rev-parse", "--is-shallow-repository") == "true"
    assert git("rev-parse", "--abbrev-ref", "HEAD") == "HEAD"  # detached

    # The default stays a full-history clone.
    full = workspace.create_worktree(
        remote,
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
    )
    count = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=full.path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert count == "4"


# --- input validation: remotes, branches, PR urls -------------------------------------------------

SECRET = "s3cr3t-TOKEN-value"


@pytest.mark.parametrize(
    "remote",
    [
        "ssh://git@host.example.com/o/r.git",
        "ssh://host.example.com:2222/o/r",
        "https://host.example.com/o/r.git",
        "https://host.example.com:8443/o/r",
        "git@github.com:o/r.git",
        "git@github-public:salesforce-misc/centaur.git",
        "file:///srv/git/r",
        "/srv/git/r",
    ],
)
def test_validate_remote_accepts_the_supported_forms(remote: str) -> None:
    assert workspace.validate_remote(remote) == remote
    assert workspace.validate_remote(f"  {remote}  ") == remote


@pytest.mark.parametrize(
    "remote",
    [
        "",
        "   ",
        "--upload-pack=x",
        "-x",
        "git@-host:o/r",
        "git@host:-o/r",
        "-git@host:o/r",
        "ssh://-oProxyCommand=x@host/o/r",
        "ssh://git@-host/o/r",
        "ssh://host/-o/r",
        "https://host/o/-r",
        "/srv/-x/r",
        "file:///srv/-x/r",
        "git@host:o/r b",
        "/srv/git/r b",
        "git@host:o/r\nb",
        "git@host:o/\tr",
        "git@host:o/r\x01",
        "git@host:o/r\x7f",
        "ext::sh -c x",
        "ext::sh",
        "fd::3",
        "http://host/o/r",
        "git://host/o/r",
        "git+ssh://host/o/r",
        "ftp://host/o/r",
        "relative/path",
        "./repo",
        "host.example.com/o/r",
        "file://relative",
        "https://user:tok@host/o/r",
        "https://tok@host/o/r",
        "ssh://user:pw@host/o/r",
        "ssh://host:notaport/o/r",
        "https://host",
        "ssh://host/",
    ],
)
def test_validate_remote_rejects_unsafe_or_unsupported_forms(remote: str) -> None:
    with pytest.raises(ValueError):
        workspace.validate_remote(remote)


@pytest.mark.parametrize(
    "remote",
    [
        f"https://user:{SECRET}@host.example.com/o/r",
        f"https://{SECRET}@host.example.com/o/r",
        f"ssh://git:{SECRET}@host.example.com/o/r",
    ],
)
def test_validate_remote_error_names_the_field_and_never_echoes_the_credential(
    remote: str,
) -> None:
    with pytest.raises(ValueError) as excinfo:
        workspace.validate_remote(remote, field="target_repo")
    assert "target_repo" in str(excinfo.value)
    assert SECRET not in str(excinfo.value)
    assert SECRET not in repr(excinfo.value)


def _forbid_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Make every ``subprocess.run`` fail the test; returns the (always empty) call list."""
    calls: list[list[str]] = []

    def no_run(cmd: list[str], *_a: object, **_kw: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        raise AssertionError(f"no subprocess may run before validation rejects: {cmd}")

    monkeypatch.setattr(workspace.subprocess, "run", no_run)
    return calls


@pytest.mark.parametrize("branch", ["main", "release/2.0", "feature/x-y_z.1"])
def test_validate_branch_accepts_valid_branch_names(branch: str) -> None:
    assert workspace.validate_branch(branch) == branch


@pytest.mark.parametrize("branch", ["", "foo..bar", "foo.lock", "@{-1}", "a~b", "a:b", "a/"])
def test_validate_branch_rejects_what_check_ref_format_rejects(branch: str) -> None:
    with pytest.raises(ValueError):
        workspace.validate_branch(branch)


@pytest.mark.parametrize(
    "branch", ["-x", "--upload-pack=x", "a b", "a\tb", "a\nb", "a\x01b", " -x"]
)
def test_validate_branch_rejects_options_and_whitespace_without_a_subprocess(
    branch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    with pytest.raises(ValueError) as excinfo:
        workspace.validate_branch(branch, field="target_branch")
    assert "target_branch" in str(excinfo.value)
    assert calls == []


def test_validate_pr_url_accepts_a_pull_request_url() -> None:
    url = "https://github.com/acme/foo/pull/7"
    assert workspace.validate_pr_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://github.com/acme/foo/pull/7",
        "https://github.com/acme/foo/pull/",
        "https://github.com/acme/foo/pull/x",
        "https://github.com/acme/foo/pulls/7",
        "https://github.com/-o/r/pull/1",
        "https://github.com/o/-r/pull/1",
        "https://-host/o/r/pull/1",
        "--repo=x",
        "-https://github.com/o/r/pull/1",
        "https://u:t@github.com/o/r/pull/1",
        "https://github.com:8443/o/r/pull/1",
        "https://github.com/o/r/pull/1/files",
        "https://github.com/x/o/r/pull/1",
        "https://github.com/o/r/pull/1 2",
        "github.com/o/r/pull/1",
    ],
)
def test_validate_pr_url_rejects_anything_but_https_host_owner_repo_pull_number(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    with pytest.raises(ValueError):
        workspace.validate_pr_url(url)
    assert calls == []


def test_remote_from_pr_url_maps_a_valid_pr_url_and_rejects_a_malformed_one() -> None:
    assert (
        workspace.remote_from_pr_url("https://github.com/acme/foo/pull/7")
        == "git@github.com:acme/foo.git"
    )
    with pytest.raises(ValueError):
        workspace.remote_from_pr_url("https://github.com/-acme/foo/pull/7")
    with pytest.raises(ValueError):
        workspace.remote_from_pr_url("--repo=x")


@pytest.mark.parametrize(
    "ref",
    [
        "ext::ssh://host/o/r",
        "ssh://-oProxyCommand=x@host/o/r",
        "git@-host:o/r",
        "/srv/-x/r",
        "https://user:tok@github.com/acme/brain",
        "http://github.com/acme/brain",
        "github.com/-acme/brain",
        "github.com/acme/-brain",
    ],
)
def test_context_remote_rejects_option_looking_or_unsupported_entries(ref: str) -> None:
    with pytest.raises(ValueError):
        workspace.context_remote(ref)


def test_pull_request_ref_rejects_a_malformed_pr_url_before_any_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    with pytest.raises(ValueError):
        workspace.pull_request_ref(
            "git@github.com:acme/foo.git",
            "--repo=x",
            repos_dir=tmp_path / "repos",
            locks_dir=tmp_path / "locks",
        )
    assert calls == []


@pytest.mark.parametrize(
    "override",
    [
        "ssh://-oProxyCommand=x@host/o/r",
        "https://user:tok@github.com/upstream-org/foo",
        "http://github.com/upstream-org/foo",
        "git@-github.com:upstream-org/foo.git",
    ],
)
def test_resolve_pr_target_with_an_invalid_override_falls_back_without_gh(
    override: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = _ForkGh()
    monkeypatch.setattr(subprocess, "run", gh)
    assert workspace.resolve_pr_target(FORK, override=override) == ORIGIN
    assert gh.calls == []


# --- marker tests: an option-looking value never reaches git as an option -------------------------


def _bare_origin(tmp_path: Path, *, branches: tuple[str, ...] = ()) -> str:
    """A local bare origin (cloned from a work repo with one commit and ``branches``)."""
    work = _init_origin(tmp_path / "work", branches=branches)
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "--bare", work, str(bare)], check=True, capture_output=True)
    return str(bare)


def _upload_pack_payload(tmp_path: Path) -> tuple[Path, Path]:
    """An executable script that touches a marker file; returns ``(script, marker)``."""
    marker = tmp_path / "pwned"
    script = tmp_path / "evil.sh"
    script.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 1\n")
    script.chmod(0o755)
    return script, marker


def _spy_git(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record every git/gh argv ``workspace`` runs (still running it)."""
    calls: list[list[str]] = []
    real_run = subprocess.run

    def spy(cmd: list[str], *a: object, **kw: object) -> object:
        calls.append(list(cmd))
        return real_run(cmd, *a, **kw)  # type: ignore[call-overload]

    monkeypatch.setattr(workspace.subprocess, "run", spy)
    return calls


def test_upload_pack_marker_positive_control(tmp_path: Path) -> None:
    # The payload is live: handed to git as an option, it runs.
    origin = _bare_origin(tmp_path)
    script, marker = _upload_pack_payload(tmp_path)
    subprocess.run(
        ["git", "ls-remote", f"--upload-pack={script}", origin], capture_output=True, check=False
    )
    assert marker.exists()


def test_sync_mirror_refuses_an_upload_pack_remote_before_any_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, marker = _upload_pack_payload(tmp_path)
    calls = _spy_git(monkeypatch)
    with pytest.raises((ValueError, workspace.GitError)):
        workspace.sync_mirror(
            f"--upload-pack={script}", repos_dir=tmp_path / "repos", locks_dir=tmp_path / "locks"
        )
    assert not marker.exists()
    assert calls == []


def test_sync_mirror_refuses_an_upload_pack_base_before_any_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _bare_origin(tmp_path)
    script, marker = _upload_pack_payload(tmp_path)
    calls = _spy_git(monkeypatch)
    with pytest.raises((ValueError, workspace.GitError)):
        workspace.sync_mirror(
            origin,
            repos_dir=tmp_path / "repos",
            locks_dir=tmp_path / "locks",
            base=f"--upload-pack={script}",
        )
    assert not marker.exists()
    assert calls == []


def test_remote_default_branch_refuses_an_upload_pack_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, marker = _upload_pack_payload(tmp_path)
    calls = _spy_git(monkeypatch)
    # Raises instead of quietly falling back to ``main``.
    with pytest.raises((ValueError, workspace.GitError)):
        workspace.remote_default_branch(f"--upload-pack={script}")
    assert not marker.exists()
    assert calls == []


def test_remote_branch_exists_refuses_an_upload_pack_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _bare_origin(tmp_path)
    mirror = workspace.sync_mirror(
        origin, repos_dir=tmp_path / "repos", locks_dir=tmp_path / "locks"
    )
    script, marker = _upload_pack_payload(tmp_path)
    calls = _spy_git(monkeypatch)
    with pytest.raises((ValueError, workspace.GitError)):
        workspace.remote_branch_exists(mirror, f"--upload-pack={script}")
    assert not marker.exists()
    assert calls == []


@pytest.mark.parametrize("field", ["target_repo", "target_branch"])
def test_a_stored_upload_pack_manifest_row_cannot_inject_through_open_work_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # A row written before validation existed (straight through state.put_manifest) reaches the
    # sinks directly; the base is taken from the row, as @requires(pin_base=True) does.
    from centaur import state

    origin = _bare_origin(tmp_path)
    script, marker = _upload_pack_payload(tmp_path)
    payload = f"--upload-pack={script}"
    state_db = tmp_path / "state" / "state.db"
    row = state.Manifest(
        task_id="task-1",
        target_repo=payload if field == "target_repo" else origin,
        target_branch=payload if field == "target_branch" else "",
    )
    state.put_manifest(state_db, row)
    stored = state.get_manifest(state_db, "task-1")
    assert stored is not None
    calls = _spy_git(monkeypatch)
    with pytest.raises((ValueError, workspace.GitError)):
        workspace.open_work_session(
            stored.target_repo,
            "task-1",
            repos_dir=tmp_path / "repos",
            worktrees_dir=tmp_path / "worktrees",
            gitdirs_dir=tmp_path / "gitdirs",
            locks_dir=tmp_path / "locks",
            state_db=state_db,
            base=stored.target_branch or None,
        )
    assert not marker.exists()
    assert calls == []


# --- transport restriction on network-facing git calls ------------------------------------------


def _hostile_global_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str) -> Path:
    """A global git config that allows every transport and rewrites ``origin`` to an ``ext::``
    command touching a marker; returns the marker path."""
    marker = tmp_path / "ext-ran"
    gitconfig = tmp_path / "hostile.gitconfig"
    gitconfig.write_text(
        "[user]\n\tname = t\n\temail = t@example.com\n"
        "[protocol]\n\tallow = always\n"
        f'[url "ext::sh -c touch% {marker}"]\n\tinsteadOf = {origin}\n'
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    return marker


def test_ext_transport_positive_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    origin = _bare_origin(tmp_path)
    marker = _hostile_global_config(tmp_path, monkeypatch, origin)
    subprocess.run(["git", "ls-remote", origin], capture_output=True, check=False)
    assert marker.exists()


def test_sync_mirror_clone_restricts_transports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _bare_origin(tmp_path)
    marker = _hostile_global_config(tmp_path, monkeypatch, origin)
    with pytest.raises(workspace.GitError):
        workspace.sync_mirror(origin, repos_dir=tmp_path / "repos", locks_dir=tmp_path / "locks")
    assert not marker.exists()


def test_mirror_push_restricts_transports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_identity: Path
) -> None:
    wt = _session(tmp_path)
    (wt.path / "a.py").write_text("a\n")
    workspace.commit_all(wt, "feat: a")
    origin = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=wt.mirror,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    # Only the push is rewritten (pushInsteadOf), so the session -> mirror fetch is unaffected.
    marker = tmp_path / "ext-ran"
    host_identity.write_text(
        host_identity.read_text()
        + "[protocol]\n\tallow = always\n"
        + f'[url "ext::sh -c touch% {marker}"]\n\tpushInsteadOf = {origin}\n'
    )
    with pytest.raises(workspace.GitError):
        workspace.push_session_branch(wt)
    assert not marker.exists()


def test_remote_default_branch_restricts_transports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _bare_origin(tmp_path)
    marker = _hostile_global_config(tmp_path, monkeypatch, origin)
    workspace.remote_default_branch(origin)
    assert not marker.exists()


def test_remote_branch_exists_restricts_transports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _bare_origin(tmp_path)
    mirror = workspace.sync_mirror(
        origin, repos_dir=tmp_path / "repos", locks_dir=tmp_path / "locks"
    )
    marker = _hostile_global_config(tmp_path, monkeypatch, origin)
    with pytest.raises(workspace.GitError):
        workspace.remote_branch_exists(mirror, "main")
    assert not marker.exists()


def test_local_bare_origins_keep_working_under_the_transport_restriction(tmp_path: Path) -> None:
    origin = _bare_origin(tmp_path, branches=("release/2.0",))
    repos, locks = tmp_path / "repos", tmp_path / "locks"
    assert workspace.remote_default_branch(origin) == "main"
    assert workspace.remote_default_branch(Path(origin).as_uri()) == "main"
    mirror = workspace.sync_mirror(origin, repos_dir=repos, locks_dir=locks, base="release/2.0")
    assert workspace.sync_mirror(origin, repos_dir=repos, locks_dir=locks) == mirror
    assert workspace.remote_branch_exists(mirror, "release/2.0")
    assert workspace.remote_branch_exists(mirror, "main")
    assert not workspace.remote_branch_exists(mirror, "2.0")
    head = subprocess.run(
        ["git", "rev-parse", "--verify", "origin/release/2.0"],
        cwd=mirror,
        capture_output=True,
    )
    assert head.returncode == 0


# --- identity profiles: resolution ----------------------------------------------------------------


def _profile(**fields: str) -> config.IdentityProfile:
    return config.IdentityProfile(**fields)  # type: ignore[arg-type]


def _identity(key: str, host: str, **fields: str) -> workspace.Identity:
    return workspace.Identity(key=key, host=host, profile=_profile(**fields))


class _FakeSshG:
    """A stubbed ``subprocess.run`` answering ``ssh -G <alias>`` from a table (no other process)."""

    def __init__(self, hostnames: dict[str, str], *, returncode: int = 0) -> None:
        self.hostnames = hostnames
        self.returncode = returncode
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], *_a: object, **_kw: object) -> object:
        self.calls.append(list(cmd))
        assert list(cmd[:2]) == ["ssh", "-G"], f"unexpected subprocess: {cmd}"
        alias = cmd[-1]
        host = self.hostnames.get(alias, alias)
        stdout = f"user git\nhostname {host}\nport 22\nidentitiesonly no\n"
        if self.returncode != 0:
            return subprocess.CompletedProcess(cmd, self.returncode, stdout="", stderr="boom")
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")


def _profiles() -> dict[str, config.IdentityProfile]:
    return {
        "github.com/salesforce-misc": _profile(user_email="personal@example.com"),
        "github.com": _profile(user_email="default@example.com"),
        "git.example.com/team": _profile(user_email="team@example.com"),
    }


def test_resolve_identity_with_no_profiles_runs_no_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    assert workspace.resolve_identity({}, "git@github-public:salesforce-misc/centaur.git") is None
    assert workspace.resolve_identity({}, "https://github.com/acme/foo.git") is None
    assert calls == []


def test_resolve_identity_resolves_an_ssh_alias_with_ssh_g_case_insensitively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ssh = _FakeSshG({"github-public": "GitHub.com"})
    monkeypatch.setattr(workspace.subprocess, "run", ssh)
    ident = workspace.resolve_identity(_profiles(), "git@github-public:Salesforce-Misc/centaur.git")
    assert ident is not None
    assert ident.key == "github.com/salesforce-misc"
    assert ident.host == "github.com"
    assert ident.profile.user_email == "personal@example.com"
    assert [c[:2] for c in ssh.calls] == [["ssh", "-G"]]
    assert ssh.calls[0][-1] == "github-public"


def test_resolve_identity_resolves_an_ssh_url_alias_with_ssh_g(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ssh = _FakeSshG({"work": "git.example.com"})
    monkeypatch.setattr(workspace.subprocess, "run", ssh)
    ident = workspace.resolve_identity(_profiles(), "ssh://git@work:2222/team/proj.git")
    assert ident is not None and ident.key == "git.example.com/team"
    assert ssh.calls and ssh.calls[0][-1] == "work"


@pytest.mark.parametrize("failure", ["exit", "missing"])
def test_resolve_identity_falls_back_to_the_alias_when_ssh_g_fails(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    if failure == "exit":
        monkeypatch.setattr(workspace.subprocess, "run", _FakeSshG({}, returncode=255))
    else:

        def no_ssh(*_a: object, **_kw: object) -> object:
            raise FileNotFoundError("ssh")

        monkeypatch.setattr(workspace.subprocess, "run", no_ssh)
    profiles = {"github-public/salesforce-misc": _profile(user_name="alias")}
    ident = workspace.resolve_identity(profiles, "git@github-public:salesforce-misc/centaur.git")
    assert ident is not None and ident.key == "github-public/salesforce-misc"
    assert (
        workspace.resolve_identity(_profiles(), "git@github-public:salesforce-misc/x.git") is None
    )


@pytest.mark.parametrize(
    ("remote", "expected"),
    [
        ("https://github.com/salesforce-misc/centaur.git", "github.com/salesforce-misc"),
        ("https://GitHub.com/SALESFORCE-MISC/centaur", "github.com/salesforce-misc"),
        ("https://github.com/other-org/foo.git", "github.com"),
        ("https://git.example.com/team/proj.git", "git.example.com/team"),
        ("https://git.example.com/elsewhere/proj.git", None),
        ("https://gitlab.com/salesforce-misc/centaur.git", None),
    ],
)
def test_resolve_identity_prefers_host_org_then_host_then_none_for_https_without_ssh_g(
    monkeypatch: pytest.MonkeyPatch, remote: str, expected: str | None
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    ident = workspace.resolve_identity(_profiles(), remote)
    assert (ident.key if ident else None) == expected
    assert calls == []


@pytest.mark.parametrize("remote", ["/srv/git/foo", "file:///srv/git/foo", "file://host/x/y"])
def test_resolve_identity_gives_local_and_file_remotes_no_profile(
    monkeypatch: pytest.MonkeyPatch, remote: str
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    assert workspace.resolve_identity(_profiles(), remote) is None
    assert calls == []


def test_pr_url_identity_resolves_from_the_pr_host_and_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    ident = workspace.pr_url_identity(
        _profiles(), "https://GitHub.com/Salesforce-Misc/centaur/pull/2"
    )
    assert ident is not None and ident.key == "github.com/salesforce-misc"
    assert ident.host == "github.com"
    other = workspace.pr_url_identity(_profiles(), "https://github.com/acme/foo/pull/3")
    assert other is not None and other.key == "github.com"
    assert workspace.pr_url_identity(_profiles(), "https://gitlab.com/acme/foo/pull/3") is None
    assert workspace.pr_url_identity({}, "https://github.com/acme/foo/pull/3") is None
    assert calls == []


def test_identity_repr_shows_no_key_path_or_command() -> None:
    ident = _identity(
        "github.com/acme",
        "github.com",
        ssh_key="/secret/path/id_key",
        gh_token_command="cat /secret/token-file",
    )
    assert "/secret" not in repr(ident)
    assert "github.com/acme" in repr(ident)


# --- identity profiles: gh env --------------------------------------------------------------------

_PROFILE_TOKEN = "tok-from-profile"


class _TokenForkGh(_ForkGh):
    """:class:`_ForkGh` that lets shell (token) commands and git run for real; gh stays faked."""

    _real_run = staticmethod(subprocess.run)

    def __call__(  # type: ignore[override]
        self, cmd: list[str] | str, *a: object, **kw: object
    ) -> subprocess.CompletedProcess[str]:
        if isinstance(cmd, str) or cmd[0] not in ("gh", "ssh"):
            return self._real_run(cmd, *a, **kw)  # type: ignore[call-overload,no-any-return]
        return super().__call__(cmd, *a, **kw)


@pytest.fixture
def inherited_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GH_TOKEN", "inherited-gh-token")
    monkeypatch.setenv("GITHUB_TOKEN", "inherited-github-token")


def _token_identity(key: str = "github.com/forker", host: str = "github.com") -> workspace.Identity:
    return _identity(key, host, gh_token_command=f"printf '{_PROFILE_TOKEN}\\n'")


def test_every_gh_call_carries_the_profile_token_over_an_inherited_one(
    tmp_path: Path,
    redirected_xdg: Path,
    inherited_tokens: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ident = _token_identity()
    gh = _TokenForkGh(create_returncode=1, create_stderr="a pull request ... already exists")
    monkeypatch.setattr(subprocess, "run", gh)
    # resolve_pr_target (gh repo view), _owner_is_org (override path), gh pr create (fails as
    # already-exists) -> _existing_pr_url, the org-fork REST path and a direct _existing_pr_url.
    target = workspace.resolve_pr_target(FORK, identity=ident)
    workspace.resolve_pr_target(FORK, override=OVERRIDE, identity=ident)
    workspace.open_pull_request(
        tmp_path, head="task-1", title="t", body="b", base="main", target=target, identity=ident
    )
    workspace.open_pull_request(
        tmp_path,
        head="task-1",
        title="t",
        body="b",
        base="main",
        target=_org_fork_target(),
        identity=ident,
    )
    workspace._existing_pr_url(tmp_path, "task-1", target=ORIGIN, identity=ident)

    kinds = {tuple(c[:3]) for c, _ in gh.calls}
    assert {("gh", "repo", "view"), ("gh", "pr", "create"), ("gh", "pr", "view")} <= kinds
    assert gh.cmds("gh", "api")
    for (cmd, _), env in zip(gh.calls, gh.envs, strict=True):
        assert env is not None, cmd
        assert env["GH_TOKEN"] == _PROFILE_TOKEN, cmd
        assert "GITHUB_TOKEN" not in env, cmd
        assert env["GH_CONFIG_DIR"] == str(redirected_xdg), cmd
    # Only that gh subprocess saw the token: the process environment is unchanged.
    assert os.environ["GH_TOKEN"] == "inherited-gh-token"
    assert os.environ["GITHUB_TOKEN"] == "inherited-github-token"


def test_pull_request_ref_runs_gh_with_the_profile_token(
    tmp_path: Path, inherited_tokens: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _bare_origin(tmp_path)
    gh = _TokenForkGh(
        pr_view_stdout=json.dumps({"number": 7, "headRefName": "feat", "baseRefName": "main"})
    )
    monkeypatch.setattr(subprocess, "run", gh)
    ref = workspace.pull_request_ref(
        origin,
        "https://github.com/acme/foo/pull/7",
        repos_dir=tmp_path / "repos",
        locks_dir=tmp_path / "locks",
        identity=_token_identity("github.com/acme"),
    )
    assert ref.base_branch == "main"
    assert gh.cmds("gh", "pr", "view")
    for (cmd, _), env in zip(gh.calls, gh.envs, strict=True):
        assert env is not None and env["GH_TOKEN"] == _PROFILE_TOKEN, cmd


def test_cross_fork_gh_calls_against_the_parent_carry_the_fork_profile_token(
    tmp_path: Path, inherited_tokens: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fork (target_repo) profile is the one that pushes, so it is also used against the
    # parent: gh pr create --repo <parent> runs with the fork's token.
    fork_ident = _token_identity("github.com/forker")
    gh = _TokenForkGh()
    monkeypatch.setattr(subprocess, "run", gh)
    target = workspace.resolve_pr_target(FORK, identity=fork_ident)
    assert target.repo == PARENT_SLUG
    workspace.open_pull_request(
        tmp_path,
        head="task-1",
        title="t",
        body="b",
        base="main",
        target=target,
        identity=fork_ident,
    )
    creates = [
        (c, env)
        for (c, _), env in zip(gh.calls, gh.envs, strict=True)
        if c[:3] == list(("gh", "pr", "create"))
    ]
    assert len(creates) == 1
    cmd, env = creates[0]
    assert _flag_value(cmd, "--repo") == PARENT_SLUG
    assert env is not None and env["GH_TOKEN"] == _PROFILE_TOKEN


def test_an_enterprise_host_profile_sets_gh_enterprise_token_and_gh_host(
    redirected_xdg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_ENTERPRISE_TOKEN", "inherited-enterprise-token")
    ident = _token_identity("git.example.com/team", host="git.example.com")
    env = workspace._gh_env(identity=ident)
    assert env["GH_ENTERPRISE_TOKEN"] == _PROFILE_TOKEN
    assert env["GH_HOST"] == "git.example.com"
    assert "GITHUB_ENTERPRISE_TOKEN" not in env
    assert env["GH_CONFIG_DIR"] == str(redirected_xdg)
    assert os.environ["GITHUB_ENTERPRISE_TOKEN"] == "inherited-enterprise-token"


@pytest.mark.parametrize("host", ["", "other.invalid"])
def test_profile_cannot_run_a_token_command_for_an_unbound_or_different_host(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    calls = _forbid_subprocess(monkeypatch)
    identity = _token_identity("first.invalid", "first.invalid")
    with pytest.raises(ValueError):
        workspace._gh("pr", "view", "task-1", identity=identity, host=host)
    assert not calls


def test_an_enterprise_cloud_ghe_com_profile_sets_gh_token_like_github_com(
    redirected_xdg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "inherited-github-token")
    ident = _token_identity("acme.ghe.com/team", host="acme.ghe.com")
    env = workspace._gh_env(identity=ident)
    assert env["GH_TOKEN"] == _PROFILE_TOKEN
    assert "GITHUB_TOKEN" not in env
    assert "GH_ENTERPRISE_TOKEN" not in env and "GH_HOST" not in env


def test_without_an_identity_the_gh_env_passes_an_inherited_token_through(
    redirected_xdg: Path, inherited_tokens: None
) -> None:
    for env in (workspace._gh_env(), workspace._gh_env(identity=None)):
        assert env["GH_TOKEN"] == "inherited-gh-token"
        assert env["GITHUB_TOKEN"] == "inherited-github-token"
        assert env["GH_CONFIG_DIR"] == str(redirected_xdg)
    # A profile that sets no token command leaves gh auth as it is too.
    env = workspace._gh_env(identity=_identity("github.com/acme", "github.com", user_name="x"))
    assert env["GH_TOKEN"] == "inherited-gh-token"


@pytest.mark.parametrize(
    ("command", "status"),
    [
        ("echo LEAKED-STDOUT; echo LEAKED-STDERR >&2; exit 7", "7"),
        ("printf ''; echo LEAKED-STDERR >&2", None),
    ],
    ids=["non-zero-exit", "prints-nothing"],
)
def test_a_failing_token_command_names_the_profile_but_not_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, status: str | None
) -> None:
    ident = _identity("github.com/acme", "github.com", gh_token_command=command)
    gh = _TokenForkGh()
    monkeypatch.setattr(subprocess, "run", gh)
    with pytest.raises((ValueError, workspace.GitError)) as info:
        workspace._gh("pr", "view", "task-1", cwd=tmp_path, identity=ident, host="github.com")
    message = str(info.value)
    assert "github.com/acme" in message
    if status is not None:
        assert status in message
    assert "LEAKED" not in message and "LEAKED" not in repr(info.value)
    assert gh.calls == [], "gh must not run without the profile's token"


# --- identity profiles: git transport -------------------------------------------------------------


def _spy_git_env(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], dict[str, str] | None]]:
    """Record every argv and ``env=`` ``workspace`` runs (still running it)."""
    calls: list[tuple[list[str], dict[str, str] | None]] = []
    real_run = subprocess.run

    def spy(cmd: list[str], *a: object, **kw: object) -> object:
        env = kw.get("env")
        calls.append((list(cmd), None if env is None else dict(env)))  # type: ignore[call-overload]
        return real_run(cmd, *a, **kw)  # type: ignore[call-overload]

    monkeypatch.setattr(workspace.subprocess, "run", spy)
    return calls


def _remote_calls(
    calls: list[tuple[list[str], dict[str, str] | None]],
) -> list[tuple[list[str], dict[str, str] | None]]:
    """The network-facing git calls (the ones carrying the transport restriction)."""
    return [(c, env) for c, env in calls if "protocol.allow=never" in c]


def _verb(cmd: list[str]) -> str:
    return next(a for a in cmd if a in {"clone", "fetch", "ls-remote", "push"})


def test_every_remote_git_call_runs_with_the_profile_ssh_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    ident = _identity("github.com/acme", "github.com", ssh_key="~/keys/id_ed25519_acme")
    expected = f"ssh -i {shlex.quote(str(home / 'keys' / 'id_ed25519_acme'))} -o IdentitiesOnly=yes"
    origin = _bare_origin(tmp_path, branches=("release",))
    repos, locks = tmp_path / "repos", tmp_path / "locks"
    calls = _spy_git_env(monkeypatch)

    assert workspace.remote_default_branch(origin, identity=ident) == "main"
    # First sync clones; the second fetches and probes the non-default base with ls-remote.
    workspace.sync_mirror(origin, repos_dir=repos, locks_dir=locks, identity=ident)
    workspace.sync_mirror(origin, repos_dir=repos, locks_dir=locks, base="release", identity=ident)
    session = workspace.open_work_session(
        origin,
        "task-9",
        repos_dir=repos,
        worktrees_dir=tmp_path / "worktrees",
        gitdirs_dir=tmp_path / "gitdirs",
        locks_dir=locks,
        state_db=tmp_path / "state" / "state.db",
        identity=ident,
    )
    assert session.identity is ident
    assert (
        workspace.remote_branch_exists(session.worktree.mirror, "task-9", identity=ident) is False
    )
    (session.worktree.path / "widget.py").write_text("x = 1\n")
    workspace.commit_all(session.worktree, "feat: widget")
    workspace.push_session_branch(session.worktree, locks_dir=locks, identity=ident)

    remote = _remote_calls(calls)
    assert {_verb(c) for c, _ in remote} == {"clone", "fetch", "ls-remote", "push"}
    for cmd, env in remote:
        assert env is not None and env.get("GIT_SSH_COMMAND") == expected, cmd
    assert "GIT_SSH_COMMAND" not in os.environ


def test_create_worktree_runs_its_mirror_sync_with_the_profile_ssh_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    ident = _identity("github.com/acme", "github.com", ssh_command="ssh -F /dev/null -o Batch=yes")
    origin = _bare_origin(tmp_path)
    calls = _spy_git_env(monkeypatch)
    workspace.create_worktree(
        origin,
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
        identity=ident,
    )
    remote = _remote_calls(calls)
    assert {_verb(c) for c, _ in remote} >= {"clone", "fetch"}
    for cmd, env in remote:
        # ssh_command is passed verbatim.
        assert env is not None and env.get("GIT_SSH_COMMAND") == "ssh -F /dev/null -o Batch=yes", (
            cmd
        )


@pytest.mark.parametrize("with_profile", [False, True], ids=["no-identity", "no-ssh-fields"])
def test_remote_git_adds_no_ssh_command_without_an_ssh_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_profile: bool
) -> None:
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)
    ident = _identity("github.com/acme", "github.com", user_name="x") if with_profile else None
    origin = _bare_origin(tmp_path)
    calls = _spy_git_env(monkeypatch)
    workspace.sync_mirror(
        origin, repos_dir=tmp_path / "repos", locks_dir=tmp_path / "locks", identity=ident
    )
    workspace.remote_default_branch(origin, identity=ident)
    remote = _remote_calls(calls)
    assert remote
    for cmd, env in remote:
        assert env is None or "GIT_SSH_COMMAND" not in env, cmd


def test_a_failing_remote_git_call_does_not_reveal_the_ssh_key_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    expanded = str(home / "keys" / "id_secret_key")
    ident = _identity("github.com/acme", "github.com", ssh_key="~/keys/id_secret_key")

    real_run = subprocess.run

    def failing_ssh(cmd: list[str], *a: object, **kw: object) -> object:
        if "ls-remote" not in cmd:
            return real_run(cmd, *a, **kw)  # type: ignore[call-overload]  # validate_branch
        # What ssh prints for an unreadable key, surfaced through git's stderr.
        raise subprocess.CalledProcessError(
            128,
            cmd,
            output="",
            stderr=(
                f"Warning: Identity file {expanded} not accessible: No such file or directory.\n"
                "fatal: Could not read from remote repository."
            ),
        )

    monkeypatch.setattr(workspace.subprocess, "run", failing_ssh)
    with pytest.raises(workspace.GitError) as info:
        workspace.remote_branch_exists(tmp_path, "task-1", identity=ident)
    for text in (str(info.value), repr(info.value)):
        assert expanded not in text
        assert "~/keys/id_secret_key" not in text
        assert "id_secret_key" not in text


# --- identity profiles: commit author and signing -------------------------------------------------


def _signing_gitconfig(tmp_path: Path) -> tuple[Path, Path]:
    """A host gitconfig that signs every commit (ssh format) through a fake ``ssh-keygen``.

    Returns ``(gitconfig, record)``: the fake program writes the ``-f`` key it was asked to sign
    with to ``record``, so a test sees which ``user.signingkey`` reached git.
    """
    record = tmp_path / "signed-with"
    program = tmp_path / "fake-ssh-keygen"
    program.write_text(
        "#!/bin/sh\n"
        'key=""; prev=""\n'
        'for a in "$@"; do [ "$prev" = "-f" ] && key="$a"; prev="$a"; last="$a"; done\n'
        f'echo "$key" > {shlex.quote(str(record))}\n'
        'printf -- "-----BEGIN SSH SIGNATURE-----\\nAAAA\\n-----END SSH SIGNATURE-----\\n"'
        ' > "$last.sig"\n'
    )
    program.chmod(0o755)
    gitconfig = tmp_path / "signing.gitconfig"
    gitconfig.write_text(
        "[user]\n\tname = Operator Person\n\temail = operator@example.com\n"
        f"\tsigningkey = {tmp_path / 'host-key'}\n"
        "[gpg]\n\tformat = ssh\n"
        f'[gpg "ssh"]\n\tprogram = {program}\n'
        "[commit]\n\tgpgsign = true\n"
    )
    return gitconfig, record


def test_commit_all_applies_the_profile_author_and_signing_key_under_host_signing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _session(tmp_path)
    gitconfig, record = _signing_gitconfig(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    profile_key = tmp_path / "profile-key"
    ident = _identity(
        "github.com/acme",
        "github.com",
        user_name="Profile Person",
        user_email="profile@example.com",
        signing_key=str(profile_key),
    )
    (wt.path / "widget.py").write_text("x = 1\n")

    workspace.commit_all(wt, "feat: add widget", identity=ident)

    assert _log_field(wt.path, "%an") == "Profile Person"
    assert _log_field(wt.path, "%ae") == "profile@example.com"
    # The host's commit.gpgsign / gpg.format still apply; only the key is the profile's.
    assert record.read_text().strip() == str(profile_key)
    raw = subprocess.run(
        ["git", "cat-file", "commit", "HEAD"], cwd=wt.path, capture_output=True, text=True
    ).stdout
    assert "gpgsig" in raw


def test_commit_all_with_only_a_profile_email_keeps_the_host_name_and_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _session(tmp_path)
    gitconfig, record = _signing_gitconfig(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    ident = _identity("github.com/acme", "github.com", user_email="profile@example.com")
    (wt.path / "widget.py").write_text("x = 1\n")

    assert workspace.commit_all_if_changed(wt, "feat: add widget", identity=ident) is True

    assert _log_field(wt.path, "%an") == "Operator Person"
    assert _log_field(wt.path, "%ae") == "profile@example.com"
    assert record.read_text().strip() == str(tmp_path / "host-key")
