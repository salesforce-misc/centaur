"""Test-only fake for ``workspace.open_work_session`` (no git, no mirror, no network).

The ``@requires(WORK_SESSION)`` resolver opens the session through ``centaur.workspace``, so a test
patches the module attribute with :func:`install_fake_open` and inspects the recorded calls. Tests
import it as a sibling module (pytest's default ``prepend`` import mode puts ``tests/`` on
``sys.path``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from centaur import state, workspace


@dataclass
class FakeOpen:
    """Records each ``open_work_session`` call and returns a fabricated :class:`WorkSession`."""

    root: Path
    calls: list[dict[str, Any]] = field(default_factory=list)
    sessions: list[workspace.WorkSession] = field(default_factory=list)
    events: list[str] | None = None
    identities: list[workspace.Identity | None] = field(default_factory=list)
    gitdirs: list[Path] = field(default_factory=list)

    def __call__(
        self,
        remote: str,
        task_id: str,
        *,
        repos_dir: Path,
        worktrees_dir: Path,
        gitdirs_dir: Path,
        locks_dir: Path,
        state_db: Path,
        base: str | None = None,
        identity: workspace.Identity | None = None,
    ) -> workspace.WorkSession:
        if self.events is not None:
            self.events.append("open")
        self.calls.append({"remote": remote, "task_id": task_id, "base": base})
        self.identities.append(identity)
        self.gitdirs.append(gitdirs_dir)
        path = self.root / workspace.repo_name(remote) / task_id
        path.mkdir(parents=True, exist_ok=True)
        session = workspace.WorkSession(
            worktree=workspace.Worktree(
                repo=remote, mirror=self.root / "mirror", path=path, branch=task_id
            ),
            manifest=state.Manifest(
                task_id=task_id, target_repo=remote, target_branch=base or "", base_sha="b" * 40
            ),
            # Passed only when set, so the fake stays usable with a WorkSession without identity.
            **({"identity": identity} if identity is not None else {}),
        )
        self.sessions.append(session)
        return session


def install_fake_open(
    monkeypatch: pytest.MonkeyPatch, root: Path, *, events: list[str] | None = None
) -> FakeOpen:
    """Patch ``centaur.workspace.open_work_session`` with a recording fake; return it."""
    fake = FakeOpen(root=root, events=events)
    monkeypatch.setattr(workspace, "open_work_session", fake)
    return fake
