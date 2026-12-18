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

    The session git config is written from a fixed template, so a commit's identity must come
    from the HOST (global) layer — which the parent deliberately keeps honouring.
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
        gitdirs_dir=tmp_path / "state" / "gitdirs",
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


def _assert_isolated_clone(git_dir: Path, mirror: Path) -> None:
    # A real directory with its own object store, never sharing the mirror's.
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
    assert wt.git_dir is not None
    _assert_isolated_clone(wt.git_dir, wt.mirror)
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


@pytest.mark.parametrize("switch", [("-c", "other"), ("--detach",)])
def test_host_branch_change_blocks_reuse_staging_and_push(
    tmp_path: Path, switch: tuple[str, ...]
) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    head = _child_commit(wt.path, "first.txt", "first", "first")
    # A host-side Git client can change the real session HEAD without changing its SHA.
    _g(wt.path, "switch", *switch)
    extra = wt.path / "extra.txt"
    extra.write_text("keep me")

    with pytest.raises(workspace.GitError):
        workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    with pytest.raises(workspace.GitError):
        workspace.commit_all_if_changed(wt, "second")
    with pytest.raises(workspace.GitError):
        workspace.push_session_branch(wt, expected_sha=head)

    assert _pg(wt, "rev-parse", "HEAD") == head
    assert _pg(wt, "diff", "--cached", "--name-only") == ""
    assert extra.read_text() == "keep me"
    assert _out(remote, "for-each-ref", "refs/heads/task-1") == ""
    assert _out(wt.mirror, "for-each-ref", "refs/centaur/") == ""


def test_push_rejects_a_stale_expected_commit(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree
    first = _child_commit(wt.path, "first.txt", "first", "first")
    second = _child_commit(wt.path, "second.txt", "second", "second")
    with pytest.raises(workspace.GitError):
        workspace.push_session_branch(wt, expected_sha=first)

    assert _out(remote, "for-each-ref", "refs/heads/task-1") == ""
    assert _out(wt.mirror, "for-each-ref", "refs/centaur/") == ""
    assert workspace.session_head_sha(wt) == second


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
        gitdirs_dir=tmp_path / "b_state" / "gitdirs",
        locks_dir=tmp_path / "b_locks",
        state_db=tmp_path / "b_state" / "state.db",
    )
    b = workspace.open_work_session(remote, "task-7", **b_dirs)  # type: ignore[arg-type]
    assert _out(b.worktree.path, "rev-parse", "HEAD") == committed_sha
    assert _tracked_tree(b.worktree.path) == tree_a
    assert b.worktree.branch == "task-7"
    # The reconstructed checkout is an isolated clone too.
    assert b.worktree.git_dir == workspace.session_git_dir(
        b_dirs["gitdirs_dir"], workspace.repo_name(remote), "task-7"
    )
    assert (b.worktree.path / ".git").is_file()
    _assert_isolated_clone(b.worktree.git_dir, b.worktree.mirror)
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
    assert session.worktree.git_dir is not None
    assert not session.worktree.git_dir.exists()
    # The durable state.db manifest row SURVIVES teardown (canonical identity + the base_sha pin).
    from centaur import state

    assert state.get_manifest(tmp_path / "state" / "state.db", "task-1") is not None
    # The pushed branch survives on the remote (so a reconstruction still works).
    assert workspace.remote_branch_exists(session.worktree.mirror, session.worktree.branch)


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


# --- parent-owned git dir -------------------------------------------------------------------------


def _git_dir(wt: workspace.Worktree) -> Path:
    assert wt.git_dir is not None, "a work session must carry its parent-owned git dir"
    return wt.git_dir


def _pg(wt: workspace.Worktree, *args: str) -> str:
    """Plain git on the PARENT-OWNED git dir (never through the worktree's ``.git``)."""
    return _out(wt.path, f"--git-dir={_git_dir(wt)}", f"--work-tree={wt.path}", *args)


def test_created_session_keeps_its_git_dir_under_the_parent_owned_gitdirs(
    tmp_path: Path,
) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    expected = workspace.session_git_dir(dirs["gitdirs_dir"], workspace.repo_name(remote), "task-1")
    assert wt.git_dir == expected
    assert expected.is_dir()
    # Outside the worktree (and so outside every turn write grant on it).
    assert not expected.is_relative_to(dirs["worktrees_dir"])
    # The worktree's .git is only a gitfile, for the child's convenience.
    assert (wt.path / ".git").is_file()
    assert _pg(wt, "rev-parse", "--abbrev-ref", "HEAD") == "task-1"
    assert _pg(wt, "rev-parse", "HEAD") == session.manifest.base_sha
    # The parent-owned config keeps the push sentinel and the mirror as origin.
    assert _pg(wt, "config", "--get", "remote.origin.pushurl") == workspace.PUSH_URL_SENTINEL
    origin_url = _pg(wt, "config", "--get", "remote.origin.url")
    assert Path(origin_url).resolve() == wt.mirror.resolve()


def test_session_commits_and_lands_with_identity_flags_and_reconstructs_the_same_layout(
    tmp_path: Path,
) -> None:
    from centaur.config import IdentityProfile

    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    ident = workspace.Identity(
        key="local",
        host="local",
        profile=IdentityProfile(user_name="Profile Person", user_email="profile@example.com"),
    )
    session = workspace.open_work_session(remote, "task-1", identity=ident, **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    (wt.path / "widget.py").write_text("print('x')\n")
    assert workspace.commit_all_if_changed(wt, "feat: widget", identity=ident) is True
    head = workspace.session_head_sha(wt)
    assert head == _pg(wt, "rev-parse", "HEAD") != session.manifest.base_sha
    assert _pg(wt, "log", "-1", "--format=%an <%ae>") == "Profile Person <profile@example.com>"
    workspace.push_session_branch(wt, locks_dir=dirs["locks_dir"], identity=ident)
    assert _out(remote, "rev-parse", "refs/heads/task-1") == head

    # Reconstructed from origin/task-1 after the local checkout is gone: same parent-owned layout.
    workspace.remove_work_session(session)
    rebuilt = workspace.open_work_session(remote, "task-1", identity=ident, **dirs)  # type: ignore[arg-type]
    assert rebuilt.reused is False
    assert rebuilt.worktree.git_dir == _git_dir(wt)
    assert (rebuilt.worktree.path / ".git").is_file()
    assert _pg(rebuilt.worktree, "rev-parse", "HEAD") == head
    assert _pg(rebuilt.worktree, "rev-parse", "--abbrev-ref", "HEAD") == "task-1"
    assert (rebuilt.worktree.path / "widget.py").read_text() == "print('x')\n"


@pytest.mark.parametrize("dot_git", ["dir", "gitfile"])
def test_a_checkout_without_a_parent_owned_git_dir_is_refused(tmp_path: Path, dot_git: str) -> None:
    # An old-layout checkout (in-tree .git dir) or a leftover gitfile: the layout is decided from
    # the parent-owned git dir alone, and neither is converted.
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    mirror = workspace.sync_mirror(remote, repos_dir=dirs["repos_dir"], locks_dir=dirs["locks_dir"])
    old = dirs["worktrees_dir"] / workspace.repo_name(remote) / "task-1"
    old.parent.mkdir(parents=True)
    clone = ["clone", "-q", str(mirror), str(old)]
    if dot_git == "gitfile":
        clone.insert(1, f"--separate-git-dir={tmp_path / 'elsewhere'}")
    _g(tmp_path, *clone)
    kind = (old / ".git").is_dir()
    assert kind is (dot_git == "dir")

    with pytest.raises(workspace.GitError, match="remove") as excinfo:
        workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    assert str(old) in str(excinfo.value)
    # Not converted: the old checkout is left as it was.
    assert (old / ".git").is_dir() is kind


def test_a_stale_git_dir_without_a_worktree_is_replaced_by_a_fresh_session(
    tmp_path: Path,
) -> None:
    # An interrupted create can leave the parent-owned git dir behind with no worktree.
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    first = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    shutil.rmtree(first.worktree.path)
    assert _git_dir(first.worktree).is_dir()

    again = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    assert again.reused is False
    assert (again.worktree.path / ".git").is_file()
    assert (again.worktree.path / "README.md").read_text() == "hi\n"
    assert _pg(again.worktree, "rev-parse", "HEAD") == first.manifest.base_sha


def _plant_hostile_git_dir(path: Path, markers: Path, evil: Path) -> None:
    """Replace ``path/.git`` with a child-made directory full of code-running config."""
    dot_git = path / ".git"
    if dot_git.is_dir() and not dot_git.is_symlink():
        shutil.rmtree(dot_git)
    else:
        dot_git.unlink()
    _g(path, "init", "-q", "-b", "main")
    for hook in ("pre-commit", "post-commit", "pre-push", "commit-msg", "post-checkout"):
        _marker_script(dot_git / "hooks" / hook, markers / f"hook-{hook}")
    evil_hooks = evil / "hooks"
    evil_hooks.mkdir(exist_ok=True)
    for hook in ("pre-commit", "post-commit"):
        _marker_script(evil_hooks / hook, markers / f"hookspath-{hook}")
    fsmonitor = _marker_script(evil / "fsmonitor.sh", markers / "fsmonitor")
    clean = _marker_script(evil / "clean.sh", markers / "filter")
    with (dot_git / "config").open("a") as fh:
        fh.write(
            f"[core]\n\tfsmonitor = {fsmonitor}\n\thooksPath = {evil_hooks}\n"
            f'[filter "x"]\n\tclean = {clean}\n\tsmudge = {clean}\n'
        )
    (path / ".gitattributes").write_text("* filter=x\n")


def _evil_dirs(tmp_path: Path) -> tuple[Path, Path]:
    evil = tmp_path / "evil"
    markers = evil / "markers"
    markers.mkdir(parents=True)
    return evil, markers


def test_a_turn_that_replaces_the_worktree_git_with_a_directory_cannot_steer_the_parent(
    tmp_path: Path,
) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    base = session.manifest.base_sha
    evil, markers = _evil_dirs(tmp_path)
    (session.worktree.path / "widget.py").write_text("print('x')\n")
    _plant_hostile_git_dir(session.worktree.path, markers, evil)

    reopened = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = reopened.worktree
    assert reopened.reused is True
    assert (wt.path / "widget.py").read_text() == "print('x')\n"
    assert workspace.worktree_has_changes(wt) is True
    assert workspace.commit_all_if_changed(wt, "feat: widget") is True
    head = workspace.session_head_sha(wt)
    workspace.push_session_branch(wt, locks_dir=dirs["locks_dir"])

    assert sorted(p.name for p in markers.iterdir()) == [], "a planted hook/config was executed"
    # The commit came from the parent-owned index and refs, on the task branch.
    assert head != base
    assert _pg(wt, "rev-parse", "refs/heads/task-1") == head
    assert _pg(wt, "rev-parse", "HEAD~1") == base
    assert "widget.py" in _pg(wt, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert _pg(wt, "log", "-1", "--format=%an <%ae>") == "Host Operator <host@example.com>"
    assert _out(remote, "rev-parse", "refs/heads/task-1") == head
    # The child's own repo saw none of it.
    assert _g(wt.path, "rev-parse", "--verify", "HEAD", check=False).returncode != 0


def test_a_turn_that_repoints_the_gitfile_cannot_redirect_parent_git(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    mirror = session.worktree.mirror
    mirror_refs = _out(mirror, "for-each-ref", "refs/heads", "refs/remotes")
    # The child points its gitfile at the shared mirror's git dir.
    (session.worktree.path / ".git").write_text(f"gitdir: {mirror / '.git'}\n")
    (session.worktree.path / "widget.py").write_text("x\n")

    reopened = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = reopened.worktree
    assert reopened.reused is True
    assert workspace.commit_all_if_changed(wt, "feat: widget") is True
    head = workspace.session_head_sha(wt)
    workspace.push_session_branch(wt, locks_dir=dirs["locks_dir"])

    assert _pg(wt, "rev-parse", "refs/heads/task-1") == head
    assert _out(remote, "rev-parse", "refs/heads/task-1") == head
    # The mirror's branches are untouched; it received no commit through the redirected gitfile.
    assert _out(mirror, "for-each-ref", "refs/heads", "refs/remotes") == mirror_refs
    assert _out(mirror, "status", "--porcelain") == ""


def test_commits_and_branch_switches_in_a_child_controlled_repo_do_not_move_the_session(
    tmp_path: Path,
) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    base = session.manifest.base_sha
    origin_main = _out(remote, "rev-parse", "refs/heads/main")
    # The child swaps in a full copy of the session repo it can write, commits, and switches to
    # main and commits there too.
    (wt.path / ".git").unlink()
    shutil.copytree(_git_dir(wt), wt.path / ".git")
    _child_commit(wt.path, "evil.py", "x\n", "child commit")
    _g(wt.path, "checkout", "-q", "-B", "main")
    _child_commit(wt.path, "evil2.py", "y\n", "child on main")

    assert workspace.session_head_sha(wt) == base
    assert _pg(wt, "rev-parse", "--abbrev-ref", "HEAD") == "task-1"
    assert workspace.commit_all_if_changed(wt, "feat: parent") is True
    head = workspace.session_head_sha(wt)
    assert _pg(wt, "rev-parse", "HEAD~1") == base
    workspace.push_session_branch(wt, locks_dir=dirs["locks_dir"])
    assert _out(remote, "rev-parse", "refs/heads/task-1") == head
    assert _out(remote, "rev-parse", "refs/heads/main") == origin_main


def test_copy_session_index_gives_the_turn_a_private_index(tmp_path: Path) -> None:
    remote = _init_origin(tmp_path / "origin")
    session = workspace.open_work_session(remote, "task-1", **_dirs(tmp_path))  # type: ignore[arg-type]
    wt = session.worktree
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    parent_index = _git_dir(wt) / "index"
    before = parent_index.read_bytes()

    copy = workspace.copy_session_index(wt, scratch)
    assert copy.parent == scratch
    assert copy.read_bytes() == before

    # The child stages through its copy; the parent's index never sees it.
    (wt.path / "staged.py").write_text("s\n")
    env = {**os.environ, "GIT_INDEX_FILE": str(copy)}
    subprocess.run(["git", "add", "staged.py"], cwd=wt.path, env=env, check=True)
    assert (
        "staged.py"
        in subprocess.run(
            ["git", "diff", "--cached", "--name-only"],
            cwd=wt.path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    assert parent_index.read_bytes() == before
    assert _pg(wt, "diff", "--cached", "--name-only") == ""


# --- nested repos and gitlinks (no planted filter may ever run in the parent) ---------------------


def _nested_filter_repo(path: Path, clean: Path, *, gitfile_dir: Path | None = None) -> None:
    """Make ``path`` a nested repo with a committed file, a ``filter.x.clean`` and a dirty edit.

    With ``gitfile_dir``, the nested ``.git`` is a gitfile pointing at that dir.
    """
    path.mkdir(parents=True, exist_ok=True)
    init = ["init", "-q", "-b", "main"]
    if gitfile_dir is not None:
        init.append(f"--separate-git-dir={gitfile_dir}")
    _g(path, *init)
    (path / "a.txt").write_text("a\n")
    _g(path, "add", "a.txt")
    _g(path, "-c", "user.name=c", "-c", "user.email=c@example.com", "commit", "-qm", "s")
    _g(path, "config", "filter.x.clean", str(clean))
    (path / ".gitattributes").write_text("* filter=x\n")
    (path / "a.txt").write_text("changed\n")


def _land_path(wt: workspace.Worktree, locks_dir: Path) -> None:
    """What land does on a session: commit what changed, read HEAD, push (a refusal is fine)."""
    try:
        workspace.commit_all_if_changed(wt, "feat: land")
    except workspace.GitError:
        pass
    workspace.session_head_sha(wt)
    workspace.push_session_branch(wt, locks_dir=locks_dir)


def _gitlinks(wt: workspace.Worktree, *tree: str) -> list[str]:
    listing = _pg(wt, "ls-tree", "-r", *tree) if tree else _pg(wt, "ls-files", "-s")
    return [line for line in listing.splitlines() if line.startswith("160000")]


@pytest.mark.parametrize(
    "where", ["sub", "gitfile-sub", "a/b/c/deep"], ids=["nested-dir", "nested-gitfile", "deep"]
)
def test_an_untracked_nested_repo_filter_never_runs_and_is_never_committed(
    tmp_path: Path, where: str
) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    evil, markers = _evil_dirs(tmp_path)
    clean = _marker_script(evil / "clean.sh", markers / "filter")
    nested = wt.path / where
    _nested_filter_repo(
        nested, clean, gitfile_dir=evil / "nested-git" if where == "gitfile-sub" else None
    )
    (wt.path / "widget.py").write_text("x\n")

    assert workspace.worktree_has_changes(wt) is True
    with pytest.raises(workspace.GitError):
        workspace.commit_all(wt, "feat: widget")
    # Nothing was committed and no gitlink was left staged in the parent's index.
    assert workspace.session_head_sha(wt) == session.manifest.base_sha
    assert _gitlinks(wt) == []
    # A later edit inside the nested repo and a second pass (as land would make) still run nothing.
    (nested / "a.txt").write_text("changed again\n")
    assert workspace.worktree_has_changes(wt) is True
    _land_path(wt, dirs["locks_dir"])
    assert _gitlinks(wt, "HEAD") == []
    assert sorted(p.name for p in markers.iterdir()) == [], "a nested filter ran in the parent"


def test_a_nested_repo_planted_after_the_walk_is_refused_and_unstaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The background process left by a turn plants the nested repo between any filesystem check
    # and staging: the refusal must come from the parent's own index, not from the walk.
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    evil, markers = _evil_dirs(tmp_path)
    clean = _marker_script(evil / "clean.sh", markers / "filter")
    (wt.path / "widget.py").write_text("x\n")

    real_run = subprocess.run
    planted: list[bool] = []

    def plant_before_add(cmd: list[str], *args: object, **kwargs: object) -> object:
        if not planted and cmd and cmd[0] == "git" and "add" in cmd:
            planted.append(True)
            _nested_filter_repo(wt.path / "late", clean)
        return real_run(cmd, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(workspace.subprocess, "run", plant_before_add)
    with pytest.raises(workspace.GitError, match="late"):
        workspace.commit_all(wt, "feat: widget")
    monkeypatch.setattr(workspace.subprocess, "run", real_run)

    assert planted, "commit_all never staged"
    assert _gitlinks(wt) == []
    assert workspace.session_head_sha(wt) == session.manifest.base_sha
    assert sorted(p.name for p in markers.iterdir()) == []


def test_a_gitlink_the_child_staged_in_its_private_index_never_reaches_the_parent(
    tmp_path: Path,
) -> None:
    remote = _init_origin(tmp_path / "origin")
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    evil, markers = _evil_dirs(tmp_path)
    clean = _marker_script(evil / "clean.sh", markers / "filter")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    copy = workspace.copy_session_index(wt, scratch)
    _nested_filter_repo(wt.path / "sub", clean)
    # The child stages the nested repo as a gitlink before its turn ends.
    subprocess.run(
        ["git", "add", "sub"],
        cwd=wt.path,
        env={**os.environ, "GIT_INDEX_FILE": str(copy)},
        check=True,
        capture_output=True,
    )
    shutil.rmtree(scratch)

    assert _gitlinks(wt) == []
    assert workspace.worktree_has_changes(wt) is True
    _land_path(wt, dirs["locks_dir"])
    assert _gitlinks(wt) == []
    assert _gitlinks(wt, "HEAD") == []
    assert sorted(p.name for p in markers.iterdir()) == [], "a nested filter ran in the parent"


def _init_origin_with_gitlink(path: Path, sub: str, *, gitmodules: bool) -> tuple[str, str]:
    """An origin whose base commit carries a gitlink at ``sub``; returns (bare remote, link sha)."""
    remote = _init_origin(path)
    inner = path / sub
    inner.mkdir(parents=True)
    _g(inner, "init", "-q", "-b", "main")
    (inner / "lib.txt").write_text("lib\n")
    _g(inner, "add", "-A")
    _g(inner, "-c", "user.name=l", "-c", "user.email=l@example.com", "commit", "-qm", "lib")
    link = _out(inner, "rev-parse", "HEAD")
    if gitmodules:
        (path / ".gitmodules").write_text(
            f'[submodule "{sub}"]\n\tpath = {sub}\n\turl = https://example.invalid/lib.git\n'
        )
    _g(path, "add", "-A")
    _g(path, "commit", "-qm", "add submodule")
    _g(path, "push", "-q", "pushremote", "main")
    return remote, link


def test_a_populated_base_gitlink_filter_never_runs_in_the_parent(tmp_path: Path) -> None:
    # The base HEAD already holds a gitlink; the child populates it with a hostile repo and an
    # in-tree .gitmodules asking git to always descend into it.
    remote, _link = _init_origin_with_gitlink(tmp_path / "origin", "sub", gitmodules=False)
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    evil, markers = _evil_dirs(tmp_path)
    clean = _marker_script(evil / "clean.sh", markers / "filter")
    _nested_filter_repo(wt.path / "sub", clean)
    (wt.path / ".gitmodules").write_text(
        '[submodule "sub"]\n\tpath = sub\n\turl = https://example.invalid/x.git\n\tignore = none\n'
    )
    (wt.path / "widget.py").write_text("x\n")

    assert workspace.worktree_has_changes(wt) is True
    assert workspace.commit_all_if_changed(wt, "feat: widget") is True
    _land_path(wt, dirs["locks_dir"])
    assert sorted(p.name for p in markers.iterdir()) == [], "a nested filter ran in the parent"


def test_a_base_with_a_real_submodule_commits_and_lands_with_the_gitlink_unchanged(
    tmp_path: Path,
) -> None:
    remote, link = _init_origin_with_gitlink(tmp_path / "origin", "vendor/lib", gitmodules=True)
    dirs = _dirs(tmp_path)
    session = workspace.open_work_session(remote, "task-1", **dirs)  # type: ignore[arg-type]
    wt = session.worktree
    # The child even populates the submodule at another commit; the parent must not record it.
    inner = wt.path / "vendor" / "lib"
    _g(inner, "init", "-q", "-b", "main")
    (inner / "other.txt").write_text("other\n")
    _g(inner, "add", "-A")
    _g(inner, "-c", "user.name=l", "-c", "user.email=l@example.com", "commit", "-qm", "other")
    (wt.path / "README.md").write_text("changed\n")

    assert workspace.worktree_has_changes(wt) is True
    assert workspace.commit_all_if_changed(wt, "docs: readme") is True
    head = workspace.session_head_sha(wt)
    workspace.push_session_branch(wt, locks_dir=dirs["locks_dir"])

    assert _out(remote, "rev-parse", "refs/heads/task-1") == head
    assert _gitlinks(wt, "HEAD") == [f"160000 commit {link}\tvendor/lib"]
    assert _pg(wt, "show", "HEAD:README.md") == "changed"
