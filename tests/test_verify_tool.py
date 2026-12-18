"""``centaur_verify`` gets its work session from ``@requires(WORK_SESSION, pr_url_arg="pr_url")``.

The decorator resolves the target repo (the manifest's, else derived from ``pr_url``), takes the
task's session lock and opens the session with verify's base (the PR's base branch when a ``pr_url``
is given, else none). The flow (``run_verify``) is stubbed: these tests pin what the tool resolves
and records, not the verify turn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from _toollog_read import recent_tools
from _work_session import FakeOpen, install_fake_open
from centaur import state, workspace
from centaur.config import ImplementConfig, LLMConfig, ServerSettings, Settings
from centaur.tools import verify as verify_tool
from centaur.workflows.verify import VerifyResultOut

TARGET = "git@github.com:acme/foo.git"
PR_URL = "https://github.com/acme/foo/pull/7"


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(), implement=ImplementConfig(), state_dir=str(tmp_path / "state")
    )
    s = Settings(path=tmp_path / "config.toml", server=server)
    monkeypatch.setattr(verify_tool, "load_settings", lambda: s)
    return s


@pytest.fixture
def fake_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeOpen:
    return install_fake_open(monkeypatch, tmp_path / "worktrees")


@pytest.fixture
def pr_refs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Stub ``pull_request_ref`` (no gh, no mirror): the PR's base branch is ``release``."""
    seen: list[tuple[str, str]] = []

    def fake_ref(
        remote: str,
        pr_url: str,
        *,
        repos_dir: Path,
        locks_dir: Path,
        identity: workspace.Identity | None = None,
    ) -> workspace.PullRequestRef:
        seen.append((remote, pr_url))
        return workspace.PullRequestRef(number=7, head_branch="feature", base_branch="release")

    monkeypatch.setattr(workspace, "pull_request_ref", fake_ref)
    return seen


@pytest.fixture
def flow(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, workspace.WorkSession]]:
    """Stub the runner and ``run_verify``; record the (inputs, session) the tool hands the flow."""
    calls: list[tuple[Any, workspace.WorkSession]] = []

    class _Runner:
        def close(self) -> None: ...

    async def fake_run_verify(
        inputs: Any, session: workspace.WorkSession, _deps: Any
    ) -> VerifyResultOut:
        calls.append((inputs, session))
        return VerifyResultOut(status="ok", task_id=inputs.task_id, verdict="pass")

    monkeypatch.setattr(verify_tool, "_implement_runner", lambda *_a: _Runner())
    monkeypatch.setattr(verify_tool, "run_verify", fake_run_verify)
    return calls


def _rows(settings: Settings) -> list[dict[str, Any]]:
    return [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_verify"]


def _seed(settings: Settings, task_id: str = "task-1") -> None:
    state.put_manifest(settings.state_db, state.Manifest(task_id=task_id, target_repo=TARGET))


async def test_verify_with_a_manifest_opens_the_session_on_its_repo_with_no_base(
    settings: Settings,
    fake_open: FakeOpen,
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    _seed(settings)
    payload = await verify_tool.centaur_verify(task_id="task-1")
    assert payload["status"] == "ok"
    assert fake_open.calls == [{"remote": TARGET, "task_id": "task-1", "base": None}]
    [(inputs, session)] = flow
    assert session is fake_open.sessions[0]
    assert (inputs.target_repo, inputs.task_id) == (TARGET, "task-1")
    # The lock is released once the tool returns.
    with workspace.session_lock(settings.state_dir / "locks", "task-1"):
        pass


async def test_verify_with_a_manifest_and_pr_url_uses_the_pr_base(
    settings: Settings,
    fake_open: FakeOpen,
    pr_refs: list[tuple[str, str]],
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    _seed(settings)
    await verify_tool.centaur_verify(task_id="task-1", pr_url=PR_URL)
    assert pr_refs == [(TARGET, PR_URL)]
    assert fake_open.calls == [{"remote": TARGET, "task_id": "task-1", "base": "release"}]
    assert flow[0][1] is fake_open.sessions[0]


async def test_verify_by_pr_without_a_manifest_derives_the_repo_from_the_pr(
    settings: Settings,
    fake_open: FakeOpen,
    pr_refs: list[tuple[str, str]],
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    derived = workspace.remote_from_pr_url(PR_URL)
    await verify_tool.centaur_verify(task_id="task-1", pr_url=PR_URL)
    assert pr_refs == [(derived, PR_URL)]
    assert fake_open.calls == [{"remote": derived, "task_id": "task-1", "base": "release"}]
    [(inputs, session)] = flow
    assert session is fake_open.sessions[0]
    assert inputs.target_repo == derived
    rows = _rows(settings)
    assert len(rows) == 1 and rows[0]["status"] == "ok"
    assert rows[0]["attributes"]["target_repo"] == derived


async def test_verify_refuses_an_abandoned_task_even_with_a_pr_url(
    settings: Settings,
    fake_open: FakeOpen,
    pr_refs: list[tuple[str, str]],
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    _seed(settings)
    state.abandon_manifest(settings.state_db, "task-1")
    with pytest.raises(state.TaskAbandonedError):
        await verify_tool.centaur_verify(task_id="task-1", pr_url=PR_URL)
    assert fake_open.calls == []
    assert flow == []
    rows = _rows(settings)
    assert len(rows) == 1 and rows[0]["status"] == "error"


async def test_verify_without_a_manifest_or_pr_url_records_an_error_row(
    settings: Settings,
    fake_open: FakeOpen,
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    with pytest.raises(ValueError, match="pass pr_url"):
        await verify_tool.centaur_verify(task_id="task-1")
    assert fake_open.calls == []
    assert flow == []
    rows = _rows(settings)
    assert len(rows) == 1 and rows[0]["status"] == "error"


async def test_verify_busy_lock_records_an_error_row_and_opens_nothing(
    settings: Settings,
    fake_open: FakeOpen,
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    _seed(settings)
    with workspace.session_lock(settings.state_dir / "locks", "task-1"):
        with pytest.raises(workspace.SessionBusyError, match="a run is already active"):
            await verify_tool.centaur_verify(task_id="task-1")
    assert fake_open.calls == []
    assert flow == []
    rows = _rows(settings)
    assert len(rows) == 1 and rows[0]["status"] == "error"
    assert rows[0]["manifest_id"] == "task-1"


BAD_PR_URLS = [
    "--repo=x",
    "http://github.com/acme/foo/pull/7",
    "https://github.com/-acme/foo/pull/7",
    "https://github.com/acme/-foo/pull/7",
    "https://u:t@github.com/acme/foo/pull/7",
    "https://github.com/acme/foo/pull/x",
    "https://github.com/acme/foo/pull/7/files",
]


@pytest.mark.parametrize("with_manifest", [True, False])
@pytest.mark.parametrize("pr_url", BAD_PR_URLS)
async def test_verify_rejects_a_malformed_pr_url_before_any_gh_or_git(
    settings: Settings,
    fake_open: FakeOpen,
    pr_refs: list[tuple[str, str]],
    flow: list[tuple[Any, workspace.WorkSession]],
    monkeypatch: pytest.MonkeyPatch,
    pr_url: str,
    with_manifest: bool,
) -> None:
    import subprocess

    def no_run(cmd: list[str], *_a: Any, **_kw: Any) -> Any:
        raise AssertionError(f"no subprocess may run for a malformed pr_url: {cmd}")

    monkeypatch.setattr(subprocess, "run", no_run)
    if with_manifest:
        _seed(settings)
    with pytest.raises(ValueError, match="pr_url"):
        await verify_tool.centaur_verify(task_id="task-1", pr_url=pr_url)
    assert pr_refs == []
    assert fake_open.calls == []
    assert flow == []
    rows = _rows(settings)
    assert len(rows) == 1 and rows[0]["status"] == "error"


# --- identity profiles: one identity per task, from target_repo or the PR URL ---------------------


def _with_identities(settings: Settings) -> None:
    from centaur.config import IdentityProfile

    settings.server.identities = {
        "github.com/acme": IdentityProfile(user_email="acme@example.com"),
        "github.com/other": IdentityProfile(user_email="other@example.com"),
    }


@pytest.fixture
def pr_identities(monkeypatch: pytest.MonkeyPatch) -> list[workspace.Identity | None]:
    """Stub ``pull_request_ref`` like ``pr_refs``, recording the identity it is handed."""
    seen: list[workspace.Identity | None] = []

    def fake_ref(
        remote: str,
        pr_url: str,
        *,
        repos_dir: Path,
        locks_dir: Path,
        identity: workspace.Identity | None = None,
    ) -> workspace.PullRequestRef:
        seen.append(identity)
        return workspace.PullRequestRef(number=7, head_branch="feature", base_branch="release")

    monkeypatch.setattr(workspace, "pull_request_ref", fake_ref)
    return seen


async def test_verify_by_pr_without_a_manifest_resolves_the_identity_from_the_pr_url(
    settings: Settings,
    fake_open: FakeOpen,
    pr_identities: list[workspace.Identity | None],
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    _with_identities(settings)
    await verify_tool.centaur_verify(task_id="task-1", pr_url="https://GitHub.com/ACME/foo/pull/7")
    [ident] = pr_identities
    assert ident is not None and ident.key == "github.com/acme"
    assert fake_open.identities == [ident]
    assert flow[0][1].identity is ident


async def test_verify_with_a_manifest_resolves_the_identity_from_target_repo(
    settings: Settings,
    fake_open: FakeOpen,
    pr_identities: list[workspace.Identity | None],
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    # The PR URL names another org; the task's identity still comes from its target_repo.
    _with_identities(settings)
    state.put_manifest(
        settings.state_db,
        state.Manifest(task_id="task-1", target_repo="https://github.com/acme/foo.git"),
    )
    await verify_tool.centaur_verify(task_id="task-1", pr_url="https://github.com/other/foo/pull/7")
    [ident] = pr_identities
    assert ident is not None and ident.key == "github.com/acme"
    [opened] = fake_open.identities
    assert opened is not None and opened.key == "github.com/acme"


async def test_verify_with_no_profiles_opens_the_session_without_an_identity(
    settings: Settings,
    fake_open: FakeOpen,
    pr_identities: list[workspace.Identity | None],
    flow: list[tuple[Any, workspace.WorkSession]],
) -> None:
    await verify_tool.centaur_verify(task_id="task-1", pr_url=PR_URL)
    assert pr_identities == [None]
    assert fake_open.identities == [None]


@pytest.mark.parametrize("profile", [True, False])
async def test_verify_refuses_cross_host_pr_before_mirror_or_credentials(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, profile: bool
) -> None:
    from centaur.config import IdentityProfile

    if profile:
        settings.server.identities["first.invalid"] = IdentityProfile(gh_token_command="unused")
    monkeypatch.setenv("GH_ENTERPRISE_TOKEN", "inherited")
    state.put_manifest(
        settings.state_db,
        state.Manifest(task_id="task-1", target_repo="https://first.invalid/org/repo"),
    )

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("lookup must stop before Git, gh or token resolution")

    monkeypatch.setattr(workspace, "sync_mirror", forbidden)
    monkeypatch.setattr(workspace, "run_secret_command", forbidden)
    monkeypatch.setattr(workspace, "_gh", forbidden)
    with pytest.raises(ValueError, match="pr_url"):
        await verify_tool.centaur_verify(
            task_id="task-1", pr_url="https://second.invalid/parent/repo/pull/7"
        )


@pytest.mark.parametrize("pinned", ["", "other.invalid", "GHES.invalid"])
async def test_verify_without_a_manifest_scopes_inherited_enterprise_tokens(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    fake_open: FakeOpen,
    flow: list[tuple[Any, workspace.WorkSession]],
    pinned: str,
) -> None:
    monkeypatch.setenv("GH_HOST", pinned)
    monkeypatch.setenv("GH_REPO", "elsewhere.invalid/foo/bar")
    tokens = ("GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN")
    for key in tokens:
        monkeypatch.setenv(key, "inherited")
    monkeypatch.setattr(workspace, "_ssh_hostname", lambda host: host)
    monkeypatch.setattr(workspace, "sync_mirror", lambda *a, **kw: settings.repos_dir)
    observed: list[dict[str, str]] = []

    def fake_gh(cmd: list[str], **kwargs: Any) -> Any:
        assert cmd[:3] == ["gh", "pr", "view"]
        observed.append(kwargs["env"])
        data = '{"number":7,"headRefName":"feature","baseRefName":"main"}'
        return workspace.subprocess.CompletedProcess(cmd, 0, stdout=data)

    monkeypatch.setattr(workspace.subprocess, "run", fake_gh)
    await verify_tool.centaur_verify(
        task_id="task-1", pr_url="https://ghes.invalid/org/repo/pull/7"
    )
    [env] = observed
    assert "GH_REPO" not in env
    for key in tokens:
        assert env.get(key) == ("inherited" if pinned.lower() == "ghes.invalid" else None)
