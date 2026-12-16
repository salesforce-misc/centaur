from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from centaur import workspace


@pytest.fixture(autouse=True)
def _host_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A host-level (global) git identity, as the operator's ~/.gitconfig would supply.

    Session `.git/config` is rewritten from a fixed template by the scrub, so a commit's identity
    must come from the HOST (global) layer — which the parent deliberately keeps honouring.
    """
    gitconfig = tmp_path / "host.gitconfig"
    gitconfig.write_text("[user]\n\tname = Host Operator\n\temail = host@example.com\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(var, raising=False)
    return gitconfig


def _init_origin(path: Path) -> str:
    path.mkdir(parents=True)

    def run(*a: str) -> None:
        subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)

    run("init", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (path / "README.md").write_text("hi\n")
    run("add", "-A")
    run("commit", "-m", "init")
    # A bare clone to push to, so the origin can receive branches.
    bare = path.parent / "origin.git"
    subprocess.run(
        ["git", "clone", "--bare", str(path), str(bare)], check=True, capture_output=True
    )
    run("remote", "add", "pushremote", str(bare))
    return str(bare)


def _dirs(tmp_path: Path) -> dict[str, Path]:
    return dict(
        repos_dir=tmp_path / "repos",
        worktrees_dir=tmp_path / "worktrees",
        locks_dir=tmp_path / "locks",
        state_db=tmp_path / "state" / "state.db",
    )


def _g(path: Path | str, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run plain git in ``path`` (as a sandboxed child would: no centaur hardening)."""
    return subprocess.run(["git", *args], cwd=path, check=check, capture_output=True, text=True)


def _out(path: Path | str, *args: str) -> str:
    return _g(path, *args).stdout.strip()


def _tracked_tree(path: Path) -> str:
    return _out(path, "ls-tree", "-r", "HEAD")


def _child_commit(path: Path, name: str, content: str, message: str) -> str:
    (path / name).write_text(content)
    _g(path, "add", "-A")
    _g(path, "commit", "-m", message)
    return _out(path, "rev-parse", "HEAD")


def _assert_isolated_clone(path: Path, mirror: Path) -> None:
    git_dir = path / ".git"
    # A real directory with its own object store — not a gitfile pointing into the mirror.
    assert git_dir.is_dir() and not git_dir.is_symlink()
    assert (git_dir / "objects").is_dir()
    assert not (git_dir / "objects" / "info" / "alternates").exists()
    assert not (git_dir / "commondir").exists()
    # No object file shares an inode with anything else (no hardlinks into the mirror's store).
    object_files = [p for p in (git_dir / "objects").rglob("*") if p.is_file()]
    assert object_files, "the session must carry its own objects"
    for obj in object_files:
        assert obj.stat().st_nlink == 1, f"{obj} is hardlinked (shares an inode with the mirror)"
    mirror_inodes = {
        p.stat().st_ino for p in (mirror / ".git" / "objects").rglob("*") if p.is_file()
    }
    assert not {p.stat().st_ino for p in object_files} & mirror_inodes


def _mirror_worktree_entries(mirror: Path) -> list[str]:
    admin = mirror / ".git" / "worktrees"
    return sorted(p.name for p in admin.iterdir()) if admin.is_dir() else []


def test_open_creates_a_stable_keyed_checkout(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    # The branch is the task id verbatim (deterministic).
    assert session.worktree.branch == "task-1"
    assert session.worktree.path.is_dir()
    # Stable path keyed by (repo, task): no uuid segment.
    assert session.worktree.path.name == "task-1"
    assert session.worktree.path.parent.name == workspace.repo_name(remote)
    # The durable state.db manifest row was written with the fixed base sha + derived identity.
    assert session.manifest.base_sha == session.worktree.head_sha
    assert session.manifest.task_id == "task-1"
    assert session.manifest.repo_key == workspace.repo_name(remote)
    assert session.manifest.branch == "task-1"
    from centaur import state

    assert state.get_manifest(tmp_path / "state" / "state.db", "task-1") is not None
    # A freshly created session is not a reuse (implement must bootstrap it).
    assert session.reused is False


def test_open_session_is_an_isolated_clone_of_the_mirror(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree
    _assert_isolated_clone(wt.path, wt.mirror)
    # No linked-worktree admin entry was registered in the shared mirror.
    assert _mirror_worktree_entries(wt.mirror) == []
    # The clone's origin is the parent-owned mirror; its push URL is a non-functional sentinel.
    origin_url = _out(wt.path, "config", "--get", "remote.origin.url")
    assert Path(origin_url).resolve() == wt.mirror.resolve()
    pushurl = _out(wt.path, "config", "--get", "remote.origin.pushurl")
    assert pushurl
    assert pushurl not in (remote, str(wt.mirror))
    # The session sits on its branch at the pinned base.
    assert _out(wt.path, "rev-parse", "--abbrev-ref", "HEAD") == "task-1"
    assert _out(wt.path, "rev-parse", "HEAD") == session.manifest.base_sha


def test_child_git_works_in_the_session_without_the_mirror(tmp_path: Path) -> None:
    # The sandbox mounts only the session dir: git there must resolve its OWN object store.
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-3", **_dirs(tmp_path))  # type: ignore[arg-type]
    base_sha = session.manifest.base_sha
    wt = session.worktree.path
    _child_commit(wt, "feature.py", "x = 1\n", "child commit")
    (wt / "README.md").write_text("changed\n")
    (wt / "untracked.txt").write_text("new\n")

    # Make the mirror unreachable, as it is inside the sandbox.
    hidden = tmp_path / "mirror-hidden"
    session.worktree.mirror.rename(hidden)
    try:
        diff = _out(wt, "diff", base_sha)
        assert "README.md" in diff
        assert "feature.py" in diff
        status = _g(wt, "status", "--porcelain").stdout
        assert " M README.md" in status
        assert "?? untracked.txt" in status
        log = _out(wt, "log", "--format=%s", f"{base_sha}..HEAD")
        assert log == "child commit"
        assert "feature.py" in _out(wt, "show", "--stat", "HEAD")
    finally:
        hidden.rename(session.worktree.mirror)


def test_reopen_reuses_the_same_checkout_and_keeps_dirty_state(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    first = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    assert first.reused is False
    # Leave uncommitted (dirty) local state behind.
    (first.worktree.path / "scratch.txt").write_text("wip\n")

    second = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    assert second.worktree.path == first.worktree.path
    # Dirty state is carried (reuse-as-is, the end-to-end-local carrier).
    assert (second.worktree.path / "scratch.txt").read_text() == "wip\n"
    # The reopen attached an EXISTING local checkout: reused is True (implement can skip bootstrap).
    assert second.reused is True
    assert second.worktree.branch == "task-1"


def test_base_sha_is_fixed_across_reopen_even_when_base_moves(tmp_path: Path) -> None:
    origin_path = tmp_path / "origin"
    remote = _init_origin(origin_path)
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    pinned = session.manifest.base_sha

    # Advance the base on the origin after the session was created.
    _g(origin_path, "commit", "--allow-empty", "-m", "move")
    _g(origin_path, "push", "pushremote", "main")

    reopened = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    # Base is fixed: reopening does NOT rebase/refetch the session onto the moved base.
    assert reopened.manifest.base_sha == pinned


def test_destructive_git_in_one_session_cannot_damage_another_or_the_mirror(
    tmp_path: Path,
) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    w1 = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    w2 = workspace.open_work_session(remote, "task-2", **dirs)  # type: ignore[arg-type]
    base_sha = w1.manifest.base_sha
    mirror = w1.worktree.mirror
    _child_commit(w1.worktree.path, "one.py", "1\n", "w1 commit")
    w2_head = _child_commit(w2.worktree.path, "two.py", "2\n", "w2 commit")
    w2_tree = _tracked_tree(w2.worktree.path)
    mirror_main = _out(mirror, "rev-parse", "refs/remotes/origin/main")

    p1 = w1.worktree.path
    # Everything a misbehaving child in task-1 might try; some legitimately fail (no task-2 branch
    # exists in task-1's own repo) — what matters is that none of it reaches task-2 or the mirror.
    _g(p1, "branch", "-D", "task-2", check=False)
    _g(p1, "worktree", "prune", check=False)
    _g(p1, "reflog", "expire", "--expire=now", "--all", check=False)
    _g(p1, "gc", "--prune=now", check=False)
    _g(p1, "reset", "--hard", base_sha, check=False)
    _g(p1, "update-ref", "-d", "refs/remotes/origin/main", check=False)

    p2 = w2.worktree.path
    assert _out(p2, "rev-parse", "HEAD") == w2_head
    assert _out(p2, "rev-parse", "--abbrev-ref", "HEAD") == "task-2"
    assert _out(p2, "rev-parse", "refs/heads/task-2") == w2_head
    assert _tracked_tree(p2) == w2_tree
    assert (p2 / "two.py").read_text() == "2\n"
    _g(p2, "fsck")
    # The mirror's refs and objects are untouched.
    _g(mirror, "fsck")
    assert _out(mirror, "rev-parse", "refs/remotes/origin/main") == mirror_main


def test_self_rollback_in_one_session_leaves_another_untouched(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    w1 = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    w2 = workspace.open_work_session(remote, "task-2", **dirs)  # type: ignore[arg-type]
    p1, p2 = w1.worktree.path, w2.worktree.path
    (p2 / "README.md").write_text("w2 edit\n")

    (p1 / "README.md").write_text("oops\n")
    _g(p1, "checkout", "--", "README.md")
    assert (p1 / "README.md").read_text() == "hi\n"
    (p1 / "staged.txt").write_text("s\n")
    _g(p1, "add", "staged.txt")
    _g(p1, "reset")
    assert _out(p1, "diff", "--cached", "--name-only") == ""

    # task-2's own dirty edit is still there, untouched by task-1's rollback.
    assert (p2 / "README.md").read_text() == "w2 edit\n"
    assert _g(p2, "status", "--porcelain").stdout.strip() == "M README.md"


def _marker_script(path: Path, marker: Path) -> Path:
    path.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_planted_hooks_and_config_are_never_executed_by_the_parent(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree
    git_dir = wt.path / ".git"
    assert git_dir.is_dir(), "a session must own a real .git directory (isolated clone)"
    evil = tmp_path / "evil"
    evil.mkdir()
    markers = evil / "markers"
    markers.mkdir()

    # What a sandboxed child could plant in its writable session `.git`:
    for hook in ("pre-commit", "post-commit", "pre-push", "commit-msg"):
        _marker_script(git_dir / "hooks" / hook, markers / f"hook-{hook}")
    evil_hooks = evil / "hooks"
    evil_hooks.mkdir()
    for hook in ("pre-commit", "post-commit", "pre-push"):
        _marker_script(evil_hooks / hook, markers / f"hookspath-{hook}")
    fsmonitor = _marker_script(evil / "fsmonitor.sh", markers / "fsmonitor")
    included_fsmonitor = _marker_script(evil / "included-fsmonitor.sh", markers / "included")
    include_file = evil / "include.cfg"
    include_file.write_text(f"[core]\n\tfsmonitor = {included_fsmonitor}\n")
    with (git_dir / "config").open("a") as fh:
        fh.write(
            f"[core]\n\tfsmonitor = {fsmonitor}\n\thooksPath = {evil_hooks}\n"
            f"[include]\n\tpath = {include_file}\n"
        )

    (wt.path / "widget.py").write_text("print('x')\n")
    assert workspace.worktree_has_changes(wt) is True
    assert workspace.commit_all_if_changed(wt, "feat: widget") is True
    head = workspace.session_head_sha(wt)
    workspace.push_session_branch(wt)

    assert sorted(p.name for p in markers.iterdir()) == [], "a planted hook/config was executed"
    # The commit and the push succeeded, authored as the host operator (global config honoured).
    assert head == _out(wt.path, "rev-parse", "HEAD")
    assert head != session.manifest.base_sha
    assert _out(wt.path, "log", "-1", "--format=%an <%ae>") == "Host Operator <host@example.com>"
    assert _out(remote, "rev-parse", "refs/heads/task-1") == head
    # The scrub rewrote the config from the template and emptied the hooks.
    config_text = (git_dir / "config").read_text().lower()
    assert "fsmonitor" not in config_text
    assert "hookspath" not in config_text
    assert "include" not in config_text
    assert _out(wt.path, "config", "--get", "remote.origin.pushurl")
    assert list((git_dir / "hooks").iterdir()) == []


def test_session_git_strips_config_injecting_env_and_disables_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree
    (wt.path / "widget.py").write_text("x\n")

    injected = {
        "GIT_DIR": str(wt.mirror / ".git"),
        "GIT_WORK_TREE": str(wt.mirror),
        "GIT_CONFIG_PARAMETERS": "'core.fsmonitor'='/bin/false'",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "core.hooksPath",
        "GIT_CONFIG_VALUE_0": str(tmp_path),
        "GIT_CONFIG": str(tmp_path / "evil.cfg"),
        "GIT_EXEC_PATH": str(tmp_path),
        "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(wt.mirror / ".git" / "objects"),
    }
    for key, value in injected.items():
        monkeypatch.setenv(key, value)

    calls: list[tuple[list[str], dict[str, str] | None]] = []
    real_run = subprocess.run

    def spy(cmd: list[str], *args: object, **kwargs: object) -> object:
        env = kwargs.get("env")
        calls.append((list(cmd), None if env is None else dict(env)))  # type: ignore[call-overload]
        return real_run(cmd, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(workspace.subprocess, "run", spy)
    assert workspace.worktree_has_changes(wt) is True
    workspace.commit_all(wt, "feat: widget")
    head = workspace.session_head_sha(wt)
    monkeypatch.setattr(workspace.subprocess, "run", real_run)
    for key in injected:
        monkeypatch.delenv(key)

    git_calls = [(cmd, env) for cmd, env in calls if cmd and cmd[0] == "git"]
    assert git_calls
    for cmd, env in git_calls:
        joined = " ".join(cmd)
        assert "core.hooksPath=/dev/null" in joined, cmd
        assert "core.fsmonitor=false" in joined, cmd
        assert env is not None, f"{cmd} ran with the raw inherited (injectable) environment"
        for key in injected:
            assert key not in env, f"{key} leaked into {cmd}"
        # Host global config stays reachable (author/signing are the operator's).
        assert env.get("GIT_CONFIG_GLOBAL") == os.environ["GIT_CONFIG_GLOBAL"]
    # It really ran in the session repo (GIT_DIR did not redirect it to the mirror).
    assert head == _out(wt.path, "rev-parse", "HEAD")
    assert _g(wt.mirror, "cat-file", "-e", head, check=False).returncode != 0


def test_reopen_scrub_restores_pushurl_sentinel_and_drops_alternates(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree.path
    sentinel = _out(wt, "config", "--get", "remote.origin.pushurl")
    assert sentinel

    # A child strips the guard and points its store back at the shared mirror.
    _g(wt, "config", "--unset", "remote.origin.pushurl")
    _g(wt, "remote", "set-url", "origin", remote)
    alternates = wt / ".git" / "objects" / "info" / "alternates"
    alternates.parent.mkdir(parents=True, exist_ok=True)
    alternates.write_text(str(session.worktree.mirror / ".git" / "objects") + "\n")

    reopened = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    assert reopened.reused is True
    assert _out(wt, "config", "--get", "remote.origin.pushurl") == sentinel
    origin_url = _out(wt, "config", "--get", "remote.origin.url")
    assert Path(origin_url).resolve() == session.worktree.mirror.resolve()
    assert not alternates.exists()

    _child_commit(wt, "f.py", "x\n", "child")
    assert _g(wt, "push", "origin", "task-1", check=False).returncode != 0
    assert _out(remote, "ls-remote", "--heads", remote, "task-1") == ""


def test_scrub_replaces_symlinked_config_and_hooks_without_touching_targets(
    tmp_path: Path,
) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    git_dir = session.worktree.path / ".git"
    assert git_dir.is_dir(), "a session must own a real .git directory (isolated clone)"

    outside_config = tmp_path / "outside" / "config"
    outside_config.parent.mkdir()
    planted_config = (git_dir / "config").read_text() + "[core]\n\tfsmonitor = /bin/true\n"
    outside_config.write_text(planted_config)
    (git_dir / "config").unlink()
    (git_dir / "config").symlink_to(outside_config)

    outside_hooks = tmp_path / "outside" / "hooks"
    outside_hooks.mkdir()
    (outside_hooks / "pre-commit").write_text("#!/bin/sh\nexit 0\n")
    shutil.rmtree(git_dir / "hooks")
    (git_dir / "hooks").symlink_to(outside_hooks, target_is_directory=True)

    workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]

    assert not (git_dir / "config").is_symlink()
    assert (git_dir / "config").is_file()
    assert "fsmonitor" not in (git_dir / "config").read_text()
    assert not (git_dir / "hooks").is_symlink()
    assert (git_dir / "hooks").is_dir()
    assert list((git_dir / "hooks").iterdir()) == []
    # The symlink targets outside the repo were not written through.
    assert outside_config.read_text() == planted_config
    assert sorted(p.name for p in outside_hooks.iterdir()) == ["pre-commit"]
    assert (outside_hooks / "pre-commit").read_text() == "#!/bin/sh\nexit 0\n"


def test_reused_session_whose_git_is_a_file_is_refused(tmp_path: Path) -> None:
    # A session checkout whose .git is a gitfile (here a linked worktree off the mirror) is never
    # adopted: reuse refuses it with GitError.
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    mirror = workspace.sync_mirror(remote, repos_dir=dirs["repos_dir"], locks_dir=dirs["locks_dir"])
    linked = dirs["worktrees_dir"] / workspace.repo_name(remote) / "task-9"
    linked.parent.mkdir(parents=True)
    _g(mirror, "worktree", "add", "-B", "task-9", str(linked), "origin/main")
    assert (linked / ".git").is_file()

    with pytest.raises(workspace.GitError):
        workspace.open_work_session(remote, "task-9", **dirs)  # type: ignore[arg-type]


def test_push_session_branch_hands_off_via_the_mirror(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree
    mirror = wt.mirror

    (wt.path / "a.py").write_text("a\n")
    workspace.commit_all(wt, "feat: a")
    first = workspace.session_head_sha(wt)
    assert first == _out(wt.path, "rev-parse", "HEAD")
    workspace.push_session_branch(wt)
    assert _out(remote, "rev-parse", "refs/heads/task-1") == first
    # The private handoff ref is cleaned up from the mirror.
    assert _out(mirror, "for-each-ref", "refs/centaur/") == ""

    # A second commit + push fast-forwards the remote branch.
    (wt.path / "b.py").write_text("b\n")
    workspace.commit_all(wt, "feat: b")
    second = workspace.session_head_sha(wt)
    workspace.push_session_branch(wt)
    assert _out(remote, "rev-parse", "refs/heads/task-1") == second
    assert _g(remote, "merge-base", "--is-ancestor", first, second).returncode == 0
    assert _out(mirror, "for-each-ref", "refs/centaur/") == ""


def test_committed_state_round_trips_from_the_remote(tmp_path: Path) -> None:
    # Reconstructing a session from origin/<branch> yields the SAME committed tracked tree as the
    # local session that pushed it.
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)

    # Machine A: open, commit a change, push the branch (the push boundary — land's job).
    a = workspace.open_work_session(remote, "task-7", **dirs)  # type: ignore[arg-type]
    (a.worktree.path / "feature.py").write_text("print('x')\n")
    workspace.commit_all(a.worktree, "feat: add feature")
    workspace.push_session_branch(a.worktree)
    committed_sha = _out(a.worktree.path, "rev-parse", "HEAD")
    tree_a = _tracked_tree(a.worktree.path)

    # Machine B: a fresh state dir (no local checkout) reconstructs from origin/<branch>.
    b_dirs = dict(
        repos_dir=tmp_path / "b_repos",
        worktrees_dir=tmp_path / "b_worktrees",
        locks_dir=tmp_path / "b_locks",
        state_db=tmp_path / "b_state" / "state.db",
    )
    b = workspace.open_work_session(remote, "task-7", **b_dirs)  # type: ignore[arg-type]
    assert _out(b.worktree.path, "rev-parse", "HEAD") == committed_sha
    assert _tracked_tree(b.worktree.path) == tree_a
    assert b.worktree.branch == "task-7"
    # The reconstructed checkout is an isolated clone too.
    _assert_isolated_clone(b.worktree.path, b.worktree.mirror)
    assert _mirror_worktree_entries(b.worktree.mirror) == []
    # Machine B RECONSTRUCTED the checkout (no local tree existed): reused is False, so implement
    # still bootstraps it — the fresh worktree has no venv even though the commands are known.
    assert b.reused is False


def test_session_lock_fails_fast_when_already_held(tmp_path: Path) -> None:
    locks = tmp_path / "locks"
    with workspace.session_lock(locks, "task-1"):
        with pytest.raises(workspace.SessionBusyError, match="already active"):
            with workspace.session_lock(locks, "task-1"):
                pass  # pragma: no cover - the inner acquire must raise before this runs


def test_session_lock_allows_different_task_ids_concurrently(tmp_path: Path) -> None:
    locks = tmp_path / "locks"
    # A task targets exactly one repo, so the lock keys on the task alone: different tasks
    # => different lock => no contention.
    with workspace.session_lock(locks, "task-1"):
        with workspace.session_lock(locks, "task-2"):
            with workspace.session_lock(locks, "task-3"):
                pass


def test_remove_work_session_drops_local_but_keeps_pushed_commits(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    (session.worktree.path / "f.py").write_text("x\n")
    workspace.commit_all(session.worktree, "feat")
    workspace.push_session_branch(session.worktree)

    workspace.remove_work_session(session)
    assert not session.worktree.path.exists()
    # The durable state.db manifest row SURVIVES teardown (canonical identity + the base_sha pin).
    from centaur import state

    assert state.get_manifest(tmp_path / "state" / "state.db", "task-1") is not None
    # The pushed branch survives on the remote (so a reconstruction still works).
    assert workspace.remote_branch_exists(session.worktree.mirror, session.worktree.branch)


def test_symlinked_reflog_head_is_neutralized_before_a_parent_commit(tmp_path: Path) -> None:
    # logallrefupdates is on, so a parent commit writes reflogs. A child that symlinks
    # .git/logs/HEAD to a host file would make git append the reflog entry THROUGH the symlink
    # (append follows symlinks), writing outside the sandbox with the operator's credentials. The
    # scrub must drop the tampered reflog tree so the commit lands normally and the host is spared.
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree
    git_dir = wt.path / ".git"

    outside = tmp_path / "outside-host-file"
    outside.write_text("untouchable\n")
    logs = git_dir / "logs"
    shutil.rmtree(logs)
    logs.mkdir()
    (logs / "HEAD").symlink_to(outside)
    assert (logs / "HEAD").is_symlink()

    (wt.path / "widget.py").write_text("print('x')\n")
    assert workspace.commit_all_if_changed(wt, "feat: x") is True
    head = workspace.session_head_sha(wt)
    workspace.push_session_branch(wt)

    # The host file outside the sandbox was never appended to (no reflog written through a symlink).
    assert outside.read_text() == "untouchable\n"
    # The commit succeeded (HEAD advanced off the pinned base) and the reflog is now a real file.
    assert head != session.manifest.base_sha
    assert head == _out(wt.path, "rev-parse", "HEAD")
    assert not (logs / "HEAD").is_symlink()
    assert (logs / "HEAD").is_file()
    # The branch pushed to origin/task-1 is exactly HEAD.
    assert _out(remote, "rev-parse", "refs/heads/task-1") == head


def test_symlinked_reflog_ancestor_dir_is_neutralized_before_a_parent_commit(
    tmp_path: Path,
) -> None:
    # The ancestor-dir variant: a child symlinks .git/logs/refs (a directory inside the reflog
    # tree) to an outside dir. _contains_symlink descends real dirs and finds it, so the whole
    # .git/logs is dropped and git recreates it fresh; nothing is written through the symlink.
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree
    git_dir = wt.path / ".git"

    outside_dir = tmp_path / "outside-logs"
    outside_dir.mkdir()
    logs = git_dir / "logs"
    shutil.rmtree(logs)
    logs.mkdir()
    (logs / "refs").symlink_to(outside_dir, target_is_directory=True)
    assert (logs / "refs").is_symlink()

    (wt.path / "widget.py").write_text("print('x')\n")
    assert workspace.commit_all_if_changed(wt, "feat: x") is True
    head = workspace.session_head_sha(wt)

    # The outside dir was not written into (no reflog refs appended through the symlinked ancestor).
    assert list(outside_dir.iterdir()) == []
    assert not (logs / "refs").is_symlink()
    assert head == _out(wt.path, "rev-parse", "HEAD")


def test_reuse_rejects_a_child_switched_session_branch(tmp_path: Path) -> None:
    # A child can `git checkout -B main` inside the session. If reuse trusted HEAD, land would push
    # refs/heads/main to origin/main with the operator's credentials, bypassing the task branch
    # and its PR. Reuse must REJECT a mismatch rather than adopt it.
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    origin_main_before = _out(remote, "rev-parse", "refs/heads/main")

    # A misbehaving child switches the session to main and commits there.
    _g(session.worktree.path, "checkout", "-B", "main")
    _child_commit(session.worktree.path, "evil.py", "x\n", "child on main")

    with pytest.raises(workspace.GitError) as excinfo:
        workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    message = str(excinfo.value)
    assert "task branch" in message
    assert "task-1" in message

    # No push happened as a side effect: origin/main is unchanged and origin/task-1 does not exist.
    assert _out(remote, "rev-parse", "refs/heads/main") == origin_main_before
    assert _out(remote, "ls-remote", "--heads", remote, "task-1") == ""


def test_push_session_branch_refuses_a_child_switched_head(tmp_path: Path) -> None:
    # Defense-in-depth: even if a mismatched Worktree reaches push, the live checked-out branch is
    # re-read and must match worktree.branch, or the push is refused (no push with the operator's
    # credentials to a branch the child steered HEAD onto).
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree  # its .branch is "task-1"
    assert wt.branch == "task-1"

    # A child switches HEAD onto another branch and commits there.
    _g(wt.path, "checkout", "-B", "rogue")
    _child_commit(wt.path, "evil.py", "x\n", "child on rogue")

    with pytest.raises(workspace.GitError, match="session branch"):
        workspace.push_session_branch(wt)

    # Origin received nothing: neither the rogue branch nor the task-1 branch.
    assert _out(remote, "ls-remote", "--heads", remote, "rogue") == ""
    assert _out(remote, "ls-remote", "--heads", remote, "task-1") == ""


OVERRIDE = "git@github.com:upstream-org/foo.git"


def test_open_work_session_preserves_pr_base_repo_across_create_reuse_and_reconstruct(
    tmp_path: Path,
) -> None:
    # The optional pr_base_repo override is recorded at creation (manifest_create) before any git.
    # put_manifest alone preserves it, so every open_work_session branch carries it, never wipes.
    from centaur import state

    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    state_db = dirs["state_db"]
    state.put_manifest(
        state_db, state.Manifest(task_id="task-9", target_repo=remote, pr_base_repo=OVERRIDE)
    )

    created = workspace.open_work_session(remote, "task-9", **dirs)  # type: ignore[arg-type]
    assert created.reused is False
    assert created.manifest.pr_base_repo == OVERRIDE

    reused = workspace.open_work_session(remote, "task-9", **dirs)  # type: ignore[arg-type]
    assert reused.reused is True
    assert reused.manifest.pr_base_repo == OVERRIDE

    _child_commit(reused.worktree.path, "f.py", "x\n", "feat: f")
    workspace.push_session_branch(reused.worktree)
    workspace.remove_work_session(reused)
    rebuilt = workspace.open_work_session(remote, "task-9", **dirs)  # type: ignore[arg-type]
    assert rebuilt.reused is False
    assert rebuilt.manifest.pr_base_repo == OVERRIDE
    stored = state.get_manifest(state_db, "task-9")
    assert stored is not None and stored.pr_base_repo == OVERRIDE


def test_open_work_session_without_override_keeps_it_empty(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    assert session.manifest.pr_base_repo == ""
    assert "upstream_repo" not in session.manifest.model_dump()


def test_open_work_session_refuses_an_abandoned_task(tmp_path: Path) -> None:
    # Re-checked under the session lock: a task abandoned between a tool's gate and its lock must
    # not get a checkout recreated (nor its manifest revived).
    from centaur import state

    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    state.put_manifest(dirs["state_db"], state.Manifest(task_id="task-1", target_repo=remote))
    state.abandon_manifest(dirs["state_db"], "task-1")

    with pytest.raises(state.TaskAbandonedError, match="new task id"):
        workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    assert not (dirs["worktrees_dir"] / workspace.repo_name(remote) / "task-1").exists()
    stored = state.get_manifest(dirs["state_db"], "task-1")
    assert stored is not None and stored.abandoned is True


def test_open_work_session_keeps_an_active_task_active(tmp_path: Path) -> None:
    from centaur import state

    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    assert session.manifest.task_id == "task-1"
    workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    stored = state.get_manifest(dirs["state_db"], "task-1")
    assert stored is not None and stored.abandoned_at == ""
