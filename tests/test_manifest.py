"""Tests for the work-state projection (``src/centaur/manifest.py``) and the manifest tools.

The projection computes current state on read from the toollog event log — there is no stored
``stage``. The tools (``centaur_manifest_create`` / ``_get`` / ``_list`` / ``_abandon``) expose the
durable manifest row plus that projection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from centaur import manifest as projection
from centaur import plans, state, toollog, workspace
from centaur.config import LLMConfig, ServerSettings, Settings
from centaur.tools import manifest as manifest_tool

TARGET = "git@github.com:acme/foo.git"
REPO_KEY = "acme__foo"


def _settings(tmp_path: Path) -> Settings:
    server = ServerSettings(
        llm=LLMConfig(),
        state_dir=str(tmp_path / "state"),
    )
    return Settings(path=tmp_path / "config.toml", server=server)


def _row(
    tool: str,
    status: str,
    *,
    result: Any = None,
    created_at: str = "2026-11-19T00:00:00+00:00",
    attributes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "tool": tool,
        "status": status,
        "created_at": created_at,
        "result": result,
        "attributes": attributes or {},
    }


# --- projection (pure) ---------------------------------------------------------------------------


def test_projection_new_when_no_rows() -> None:
    ws = projection.project_work_state("task-1", [], plan_approved=False, abandoned=False)
    assert ws.state == "new"
    assert not ws.in_flight and not ws.planned and not ws.implemented and not ws.landed


def test_projection_planned_from_plan_approval() -> None:
    ws = projection.project_work_state("task-1", [], plan_approved=True, abandoned=False)
    assert ws.planned is True
    assert ws.state == "planned"


def test_projection_in_flight_from_pending_row() -> None:
    rows = [_row("centaur_implement", "pending")]
    ws = projection.project_work_state("task-1", rows, plan_approved=True, abandoned=False)
    assert ws.in_flight is True
    assert ws.in_flight_tool == "centaur_implement"
    assert ws.state == "in_flight:centaur_implement"


def test_projection_implemented_from_latest_ok_implement() -> None:
    rows = [
        _row("centaur_implement", "ok", created_at="2026-11-19T00:00:01+00:00"),
    ]
    ws = projection.project_work_state("task-1", rows, plan_approved=True, abandoned=False)
    assert ws.implemented is True
    assert ws.implemented_at == "2026-11-19T00:00:01+00:00"
    assert ws.state == "implemented"


def test_projection_verify_verdict_from_latest_ok_verify() -> None:
    rows = [
        _row("centaur_verify", "ok", result={"verdict": "fail"}, created_at="1"),
        _row("centaur_verify", "ok", result={"verdict": "pass"}, created_at="2"),
    ]
    ws = projection.project_work_state("task-1", rows, plan_approved=True, abandoned=False)
    assert ws.verify_verdict == "pass"  # latest wins
    assert ws.state == "verified"


def test_projection_landed_from_land_result() -> None:
    rows = [
        _row(
            "centaur_land",
            "ok",
            result={"pull_request_url": "https://x/pull/1", "pushed_sha": "abc"},
        ),
    ]
    ws = projection.project_work_state("task-1", rows, plan_approved=True, abandoned=False)
    assert ws.landed is True
    assert ws.pull_request_url == "https://x/pull/1"
    assert ws.pushed_sha == "abc"
    assert ws.state == "landed"


def test_projection_last_error() -> None:
    rows = [_row("centaur_implement", "error", attributes={"error": "SandboxError: boom"})]
    ws = projection.project_work_state("task-1", rows, plan_approved=False, abandoned=False)
    assert ws.last_error == "SandboxError: boom"
    assert ws.last_error_tool == "centaur_implement"


def test_projection_abandoned_takes_precedence() -> None:
    # Abandoned comes from the manifest row (passed in by the caller), not from scanning rows.
    rows = [_row("centaur_land", "ok", result={"pull_request_url": "u"})]
    ws = projection.project_work_state("task-1", rows, plan_approved=True, abandoned=True)
    assert ws.abandoned is True
    assert ws.state == "abandoned"  # even though it also landed


def test_projection_ignores_a_toollog_abandon_row() -> None:
    # An ok abandon event row in the toollog does not mark a task abandoned: state.db is the
    # authority.
    rows = [_row("centaur_manifest_abandon", "ok")]
    ws = projection.project_work_state("task-1", rows, plan_approved=False, abandoned=False)
    assert ws.abandoned is False
    assert ws.state == "new"


def test_projection_in_flight_takes_precedence_over_landed() -> None:
    rows = [
        _row("centaur_land", "ok", result={"pull_request_url": "u"}),
        _row("centaur_implement", "pending"),
    ]
    ws = projection.project_work_state("task-1", rows, plan_approved=True, abandoned=False)
    assert ws.state == "in_flight:centaur_implement"


def test_matches_state_filter() -> None:
    landed = projection.project_work_state(
        "task-1",
        [_row("centaur_land", "ok", result={"pull_request_url": "u"})],
        plan_approved=True,
        abandoned=False,
    )
    assert projection.matches_state_filter(landed, "")  # empty matches all
    assert projection.matches_state_filter(landed, "landed")
    assert not projection.matches_state_filter(landed, "planned")
    inflight = projection.project_work_state(
        "task-1", [_row("centaur_implement", "pending")], plan_approved=True, abandoned=False
    )
    assert projection.matches_state_filter(inflight, "in_flight")
    assert not projection.matches_state_filter(inflight, "landed")


def test_plan_is_approved_reads_the_db_row(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            status="approved",
            content=plans.PlanContent(title="t", executive_summary="s", details="d"),
        ),
    )
    assert projection.plan_is_approved(settings.state_db, "task-1") is True
    assert projection.plan_is_approved(settings.state_db, "missing-task") is False


def test_plan_is_approved_false_for_a_draft(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            status="draft",
            content=plans.PlanContent(title="t", executive_summary="s", details="d"),
        ),
    )
    assert projection.plan_is_approved(settings.state_db, "task-1") is False


# --- tools ----------------------------------------------------------------------------------------


async def test_manifest_create_is_idempotent_and_does_no_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)

    payload = await manifest_tool.centaur_manifest_create(
        task_id="task-1", target_repo=TARGET, target_branch="main"
    )
    assert payload["task_id"] == "task-1"
    assert payload["target_repo"] == TARGET
    assert payload["repo_key"] == REPO_KEY
    assert payload["branch"] == "task-1"
    assert payload["base_sha"] == ""  # no git: base_sha stays empty until the first run

    # Idempotent: a second create keeps base_sha empty and never re-pins target_branch.
    again = await manifest_tool.centaur_manifest_create(
        task_id="task-1", target_repo=TARGET, target_branch="other"
    )
    assert again["target_branch"] == "main"  # not re-pinned
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None and row.target_branch == "main"


@pytest.mark.parametrize("override", ["git@github.com:upstream-org/foo.git", "origin"])
async def test_manifest_create_records_pr_base_repo_when_supplied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)

    payload = await manifest_tool.centaur_manifest_create(
        task_id="task-1", target_repo=TARGET, pr_base_repo=override
    )
    assert payload["pr_base_repo"] == override
    assert payload["target_repo"] == TARGET  # the push remote stays the fork origin
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None and row.pr_base_repo == override

    # A re-create without an override keeps the recorded one; manifest_get surfaces it.
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    got = await manifest_tool.centaur_manifest_get(task_id="task-1")
    assert got["pr_base_repo"] == override


async def test_cross_host_base_refused_before_revising_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    target = "https://first.example/acme/foo.git"
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=target)
    before = state.get_manifest(settings.state_db, "task-1")
    assert before is not None
    with pytest.raises(ValueError):
        await manifest_tool.centaur_manifest_create(
            task_id="task-1",
            target_repo=target,
            pr_base_repo="https://second.example/acme/foo.git",
            description="new requirements",
        )
    assert state.get_manifest(settings.state_db, "task-1") == before
    assert state.get_requirements(settings.state_db, "task-1") is None


async def test_manifest_create_leaves_pr_base_repo_empty_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    payload = await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    assert payload["pr_base_repo"] == ""
    assert "upstream_repo" not in payload
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None and row.pr_base_repo == ""


def test_manifest_create_has_no_upstream_repo_parameter() -> None:
    import inspect

    fn = getattr(manifest_tool.centaur_manifest_create, "__wrapped__", None)
    params = inspect.signature(fn or manifest_tool.centaur_manifest_create).parameters
    assert "upstream_repo" not in params
    assert "pr_base_repo" in params


def test_manifest_payload_includes_pr_base_repo() -> None:
    row = state.Manifest(task_id="task-1", target_repo=TARGET, pr_base_repo="origin")
    payload = manifest_tool._manifest_payload(row)
    assert payload["pr_base_repo"] == "origin"
    assert "upstream_repo" not in payload


async def test_manifest_create_rejects_bad_task_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: _settings(tmp_path))
    with pytest.raises(ValueError, match="task_id"):
        await manifest_tool.centaur_manifest_create(task_id="has space", target_repo=TARGET)


def _spy_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record every subprocess argv (still running it); validation may only run check-ref-format."""
    import subprocess

    calls: list[list[str]] = []
    real_run = subprocess.run

    def spy(cmd: list[str], *a: Any, **kw: Any) -> Any:
        calls.append(list(cmd))
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", spy)
    return calls


def _network_calls(calls: list[list[str]]) -> list[list[str]]:
    return [c for c in calls if "check-ref-format" not in c]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target_repo", "--upload-pack=/tmp/x"),
        ("target_repo", "ext::sh -c x"),
        ("target_repo", "http://github.com/acme/foo"),
        ("target_repo", "git@-github.com:acme/foo.git"),
        ("target_repo", "https://user:tok@github.com/acme/foo"),
        ("target_repo", "/."),
        ("target_repo", "/.."),
        ("target_repo", "file:///___/.."),
        ("pr_base_repo", "--upload-pack=/tmp/x"),
        ("pr_base_repo", "ssh://-oProxyCommand=x@host/o/r"),
        ("pr_base_repo", "git://github.com/upstream-org/foo"),
        ("target_branch", "--upload-pack=/tmp/x"),
        ("target_branch", "-x"),
        ("target_branch", "a b"),
        ("target_branch", "foo..bar"),
        ("target_branch", "@{-1}"),
    ],
)
async def test_manifest_create_rejects_unsafe_inputs_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    calls = _spy_subprocess(monkeypatch)
    kwargs: dict[str, Any] = {"target_repo": TARGET, field: value}
    with pytest.raises(ValueError, match=field):
        await manifest_tool.centaur_manifest_create(
            task_id="task-1", acceptance_criteria=["a"], **kwargs
        )
    assert state.get_manifest(settings.state_db, "task-1") is None
    assert state.get_requirements(settings.state_db, "task-1") is None
    assert _network_calls(calls) == []


@pytest.mark.parametrize(
    ("target_repo", "target_branch", "pr_base_repo"),
    [
        (TARGET, "", "origin"),
        (TARGET, "main", ""),
        (TARGET, "release/2.0", "git@github.com:upstream-org/foo.git"),
        ("git@github-public:salesforce-misc/centaur.git", "", ""),
        ("git@github-public:acme/foo.git", "", "https://github.com/upstream-org/foo"),
        ("ssh://git@github.com:22/acme/foo.git", "", "https://github.com/upstream-org/foo"),
        ("https://github.com/acme/foo.git", "main", "ssh://git@github.com/upstream-org/foo"),
        ("/srv/git/foo", "", "file:///srv/git/upstream"),
    ],
)
async def test_manifest_create_accepts_and_stores_valid_forms_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_repo: str,
    target_branch: str,
    pr_base_repo: str,
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    monkeypatch.setattr(
        workspace, "_ssh_hostname", lambda h: "github.com" if h == "github-public" else h
    )
    calls = _spy_subprocess(monkeypatch)
    payload = await manifest_tool.centaur_manifest_create(
        task_id="task-1",
        target_repo=f" {target_repo} ",
        target_branch=target_branch,
        pr_base_repo=pr_base_repo,
    )
    assert payload["target_repo"] == target_repo
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None
    assert row.target_repo == target_repo
    assert row.target_branch == target_branch
    assert row.pr_base_repo == pr_base_repo
    assert _network_calls(calls) == []


async def test_manifest_create_rejected_credential_url_leaves_no_token_in_the_toollog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _toollog_read import recent_tools

    token = "ghp_s3cr3tT0kenValue"
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    with pytest.raises(ValueError, match="target_repo") as excinfo:
        await manifest_tool.centaur_manifest_create(
            task_id="task-1", target_repo=f"https://user:{token}@github.com/acme/foo"
        )
    assert token not in str(excinfo.value)
    rows = [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_manifest_create"]
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert token not in repr(rows[0])
    assert state.get_manifest(settings.state_db, "task-1") is None


async def test_manifest_get_returns_row_and_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    payload = await manifest_tool.centaur_manifest_get(task_id="task-1")
    assert payload["task_id"] == "task-1"
    assert payload["repo_key"] == REPO_KEY
    work_state = payload["work_state"]
    assert isinstance(work_state, dict)
    assert work_state["state"] == "new"


async def test_manifest_get_fatal_when_no_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: _settings(tmp_path))
    with pytest.raises(ValueError, match="no manifest"):
        await manifest_tool.centaur_manifest_get(task_id="missing-task")


async def test_manifest_get_surfaces_the_rendered_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The single-item view renders the FULL plan (plan_markdown) and its status (plan_status) so the
    # human reads it without a file.
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)

    # No plan yet: both fields are null.
    payload = await manifest_tool.centaur_manifest_get(task_id="task-1")
    assert payload["plan_markdown"] is None
    assert payload["plan_status"] is None

    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            status="approved",
            content=plans.PlanContent(
                title="Add widget", executive_summary="Adds a widget.", details="the body"
            ),
        ),
    )
    payload = await manifest_tool.centaur_manifest_get(task_id="task-1")
    assert payload["plan_status"] == "approved"
    md = payload["plan_markdown"]
    assert isinstance(md, str)
    assert "# Add widget" in md
    assert "## Executive summary\n\nAdds a widget." in md
    assert 'status: "approved"' in md


async def test_manifest_list_stays_terse_no_plan_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # manifest_list stays TERSE: it carries work_state but NOT a rendered plan (rendering every plan
    # in a list would bloat it for nothing).
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            status="approved",
            content=plans.PlanContent(title="t", executive_summary="s", details="d"),
        ),
    )
    payload = await manifest_tool.centaur_manifest_list()
    manifests = payload["manifests"]
    assert isinstance(manifests, list)
    assert "plan_markdown" not in manifests[0]
    assert "plan_status" not in manifests[0]


async def test_manifest_list_filters_by_repo_and_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    await manifest_tool.centaur_manifest_create(
        task_id="task-2", target_repo="git@github.com:acme/bar.git"
    )

    all_payload = await manifest_tool.centaur_manifest_list()
    assert all_payload["count"] == 2

    one = await manifest_tool.centaur_manifest_list(repo_key=REPO_KEY)
    assert one["count"] == 1
    manifests = one["manifests"]
    assert isinstance(manifests, list)
    assert manifests[0]["task_id"] == "task-1"

    # state_filter: both are 'new' so far.
    assert (await manifest_tool.centaur_manifest_list(state_filter="new"))["count"] == 2
    assert (await manifest_tool.centaur_manifest_list(state_filter="landed"))["count"] == 0


async def test_manifest_abandon_fatal_without_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: _settings(tmp_path))
    with pytest.raises(ValueError, match="no manifest"):
        await manifest_tool.centaur_manifest_abandon(task_id="missing-task")


async def test_manifest_tools_write_toollog_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _toollog_read import recent_tools

    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)

    rows = [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_manifest_create"]
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["manifest_id"] == "task-1"
    # The projection read it back via the indexed manifest_id column.
    tool_rows = toollog.tool_rows_for_manifest(settings.toollog_db, "task-1")
    assert any(r["tool"] == "centaur_manifest_create" for r in tool_rows)


# --- requirements (description + typed AC, written after the manifest) --------------------------


async def test_manifest_create_persists_requirements_with_tool_assigned_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)

    payload = await manifest_tool.centaur_manifest_create(
        task_id="task-1",
        target_repo=TARGET,
        description="Make the widget spin.",
        acceptance_criteria=["it spins", {"description": "it stops"}],  # type: ignore[list-item]
    )
    assert state.get_manifest(settings.state_db, "task-1") is not None
    row = state.get_requirements(settings.state_db, "task-1")
    assert row is not None
    assert row.description == "Make the widget spin."
    assert [(c.name, c.description) for c in row.acceptance_criteria] == [
        ("AC-1", "it spins"),
        ("AC-2", "it stops"),
    ]
    # The payload stays identity-first and adds the requirements dump.
    assert payload["task_id"] == "task-1"
    req = payload["requirements"]
    assert isinstance(req, dict)
    assert req["description"] == "Make the widget spin."
    assert req["acceptance_criteria"] == [
        {"name": "AC-1", "description": "it spins"},
        {"name": "AC-2", "description": "it stops"},
    ]


async def test_manifest_create_accepts_acceptance_criterion_input_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.requirements import AcceptanceCriterionInput

    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(
        task_id="task-1",
        target_repo=TARGET,
        acceptance_criteria=[AcceptanceCriterionInput(description="  typed  "), "   "],
    )
    row = state.get_requirements(settings.state_db, "task-1")
    assert row is not None
    assert [(c.name, c.description) for c in row.acceptance_criteria] == [("AC-1", "typed")]


async def test_manifest_create_resubmit_keeps_names_and_appends_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(
        task_id="task-1",
        target_repo=TARGET,
        description="desc",
        acceptance_criteria=["a", "b"],
    )
    await manifest_tool.centaur_manifest_create(
        task_id="task-1", target_repo=TARGET, acceptance_criteria=["a", "b", "c"]
    )
    row = state.get_requirements(settings.state_db, "task-1")
    assert row is not None
    assert [(c.name, c.description) for c in row.acceptance_criteria] == [
        ("AC-1", "a"),
        ("AC-2", "b"),
        ("AC-3", "c"),
    ]
    # An empty description keeps the stored one.
    assert row.description == "desc"


async def test_manifest_create_empty_inputs_keep_stored_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(
        task_id="task-1", target_repo=TARGET, description="d", acceptance_criteria=["a"]
    )
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    row = state.get_requirements(settings.state_db, "task-1")
    assert row is not None
    assert row.description == "d"
    assert [c.name for c in row.acceptance_criteria] == ["AC-1"]


async def test_manifest_create_without_requirements_writes_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    payload = await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    assert state.get_requirements(settings.state_db, "task-1") is None
    assert payload["requirements"] is None


async def test_manifest_get_returns_requirements_and_renders_them_in_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(
        task_id="task-1",
        target_repo=TARGET,
        description="Make the widget spin.",
        acceptance_criteria=["it spins"],
    )
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            status="draft",
            content=plans.PlanContent(title="t", executive_summary="s", details="d"),
        ),
    )
    payload = await manifest_tool.centaur_manifest_get(task_id="task-1")
    req = payload["requirements"]
    assert isinstance(req, dict)
    assert req["acceptance_criteria"] == [{"name": "AC-1", "description": "it spins"}]
    md = payload["plan_markdown"]
    assert isinstance(md, str)
    assert "## Requirements" in md
    assert "AC-1" in md and "it spins" in md


async def test_manifest_create_records_ac_count_attribute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _toollog_read import recent_tools

    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(
        task_id="task-1", target_repo=TARGET, acceptance_criteria=["a", "b"]
    )
    rows = [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_manifest_create"]
    assert rows[0]["attributes"]["ac_count"] == 2


async def test_requirements_write_failure_fails_tool_and_leaves_manifest_without_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.tools import plan as plan_tool

    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    monkeypatch.setattr(plan_tool, "load_settings", lambda: settings)

    def boom(*_a: object, **_k: object) -> object:
        raise state.StateError("state.db write failed: requirements")

    monkeypatch.setattr(state, "put_requirements", boom, raising=False)
    with pytest.raises(state.StateError):
        await manifest_tool.centaur_manifest_create(
            task_id="task-1", target_repo=TARGET, acceptance_criteria=["a"]
        )
    # Two separate writes: the manifest landed first, the requirements did not.
    assert state.get_manifest(settings.state_db, "task-1") is not None
    monkeypatch.undo()
    monkeypatch.setattr(plan_tool, "load_settings", lambda: settings)
    assert state.get_requirements(settings.state_db, "task-1") is None

    # The REQUIREMENTS gate refuses a subsequent plan draft.
    with pytest.raises(ValueError, match="centaur_manifest_create"):
        await plan_tool.centaur_plan(task_id="task-1", context="focus")


# --- centaur_manifest_update (amend an existing task's requirements) ------------------------------


def _ac(settings: Settings, task_id: str = "task-1") -> list[tuple[str, str]]:
    row = state.get_requirements(settings.state_db, task_id)
    assert row is not None
    return [(c.name, c.description) for c in row.acceptance_criteria]


async def _create(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    *,
    description: str = "d1",
    acceptance_criteria: list[str] | None = None,
) -> None:
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(
        task_id="task-1",
        target_repo=TARGET,
        description=description,
        acceptance_criteria=acceptance_criteria,  # type: ignore[arg-type]
    )


async def test_manifest_update_replaces_description_and_empty_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, description="d1", acceptance_criteria=["a", "b"])

    await manifest_tool.centaur_manifest_update(task_id="task-1", description="d2")
    row = state.get_requirements(settings.state_db, "task-1")
    assert row is not None and row.description == "d2"
    assert _ac(settings) == [("AC-1", "a"), ("AC-2", "b")]

    # An empty (omitted) description keeps the stored one.
    await manifest_tool.centaur_manifest_update(task_id="task-1", acceptance_criteria=["a", "b"])
    row = state.get_requirements(settings.state_db, "task-1")
    assert row is not None and row.description == "d2"
    await manifest_tool.centaur_manifest_update(task_id="task-1", description="   ")
    row = state.get_requirements(settings.state_db, "task-1")
    assert row is not None and row.description == "d2"
    assert _ac(settings) == [("AC-1", "a"), ("AC-2", "b")]


async def test_manifest_update_ac_replace_keeps_names_and_appends_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a", "b"])
    await manifest_tool.centaur_manifest_update(
        task_id="task-1", acceptance_criteria=["b", "a", "c"]
    )
    assert _ac(settings) == [("AC-2", "b"), ("AC-1", "a"), ("AC-3", "c")]


async def test_manifest_update_honours_the_high_water_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a", "b", "c"])
    await manifest_tool.centaur_manifest_update(task_id="task-1", acceptance_criteria=["a", "b"])
    assert _ac(settings) == [("AC-1", "a"), ("AC-2", "b")]
    await manifest_tool.centaur_manifest_update(
        task_id="task-1", acceptance_criteria=["a", "b", "d"]
    )
    assert _ac(settings) == [("AC-1", "a"), ("AC-2", "b"), ("AC-4", "d")]  # never AC-3


async def test_manifest_update_targeted_removal_never_reuses_the_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a", "b", "c"])
    await manifest_tool.centaur_manifest_update(
        task_id="task-1", remove_acceptance_criteria=["AC-2"]
    )
    assert _ac(settings) == [("AC-1", "a"), ("AC-3", "c")]
    await manifest_tool.centaur_manifest_update(
        task_id="task-1", acceptance_criteria=["a", "c", "e"]
    )
    assert _ac(settings) == [("AC-1", "a"), ("AC-3", "c"), ("AC-4", "e")]


async def test_manifest_update_removing_the_highest_ac_still_advances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a", "b", "c"])
    await manifest_tool.centaur_manifest_update(
        task_id="task-1", remove_acceptance_criteria=[" AC-3 "]
    )
    assert _ac(settings) == [("AC-1", "a"), ("AC-2", "b")]
    await manifest_tool.centaur_manifest_update(
        task_id="task-1", acceptance_criteria=["a", "b", "new"]
    )
    assert _ac(settings) == [("AC-1", "a"), ("AC-2", "b"), ("AC-4", "new")]


async def test_manifest_update_replace_then_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a", "b"])
    # Replace first ([a, b, c] -> AC-1, AC-2, AC-3), THEN drop AC-1 from the result. AC-3 only
    # exists after the replace, so removing it proves the order of operations.
    await manifest_tool.centaur_manifest_update(
        task_id="task-1",
        acceptance_criteria=["a", "b", "c"],
        remove_acceptance_criteria=["AC-1", "AC-3"],
    )
    assert _ac(settings) == [("AC-2", "b")]
    await manifest_tool.centaur_manifest_update(task_id="task-1", acceptance_criteria=["b", "z"])
    assert _ac(settings) == [("AC-2", "b"), ("AC-4", "z")]


@pytest.mark.parametrize("bad", ["AC-9", "foo", "ac-1", "AC-"])
async def test_manifest_update_unknown_or_malformed_removal_raises_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, description="d1", acceptance_criteria=["a", "b"])
    before = state.get_requirements(settings.state_db, "task-1")
    with pytest.raises(ValueError):
        await manifest_tool.centaur_manifest_update(
            task_id="task-1", description="changed", remove_acceptance_criteria=[bad]
        )
    after = state.get_requirements(settings.state_db, "task-1")
    assert after == before


async def test_manifest_update_rejects_removing_every_ac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, description="d1", acceptance_criteria=["a", "b"])
    before = state.get_requirements(settings.state_db, "task-1")
    with pytest.raises(ValueError, match="at least one"):
        await manifest_tool.centaur_manifest_update(
            task_id="task-1", remove_acceptance_criteria=["AC-1", "AC-2"]
        )
    assert state.get_requirements(settings.state_db, "task-1") == before


async def test_manifest_update_rejects_zero_ac_when_no_requirements_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    assert state.get_requirements(settings.state_db, "task-1") is None
    with pytest.raises(ValueError, match="at least one"):
        await manifest_tool.centaur_manifest_update(task_id="task-1", description="only prose")
    assert state.get_requirements(settings.state_db, "task-1") is None


async def test_manifest_update_missing_manifest_records_error_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _toollog_read import recent_tools

    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    with pytest.raises(ValueError, match="no manifest"):
        await manifest_tool.centaur_manifest_update(
            task_id="missing-task", acceptance_criteria=["a"]
        )
    rows = [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_manifest_update"]
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["manifest_id"] == "missing-task"
    assert state.get_manifest(settings.state_db, "missing-task") is None
    assert state.get_requirements(settings.state_db, "missing-task") is None


async def test_manifest_update_writes_one_ok_toollog_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _toollog_read import recent_tools

    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a"])
    await manifest_tool.centaur_manifest_update(task_id="task-1", acceptance_criteria=["a", "b"])
    rows = [r for r in recent_tools(settings.toollog_db) if r["tool"] == "centaur_manifest_update"]
    assert len(rows) == 1
    assert rows[0]["status"] == "ok"
    assert rows[0]["manifest_id"] == "task-1"


async def test_manifest_update_never_touches_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a"])
    state.put_manifest(
        settings.state_db,
        state.Manifest(
            task_id="task-1", target_repo=TARGET, target_branch="release", base_sha="abc123"
        ),
    )
    payload = await manifest_tool.centaur_manifest_update(
        task_id="task-1", description="new", acceptance_criteria=["a", "b"]
    )
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None
    assert (row.target_repo, row.target_branch, row.base_sha) == (TARGET, "release", "abc123")
    assert payload["target_repo"] == TARGET
    assert payload["target_branch"] == "release"
    assert payload["base_sha"] == "abc123"


def test_manifest_update_does_no_git() -> None:
    import ast
    import inspect

    fn = manifest_tool.centaur_manifest_update
    source = inspect.getsource(inspect.unwrap(fn))
    tree = ast.parse(source.lstrip() if source[:1].isspace() else source)
    names = {
        f"{n.value.id}.{n.attr}"
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
    }
    assert not any(name.startswith("workspace.") for name in names)
    assert "state.put_manifest" not in names


async def test_manifest_update_returns_manifest_plus_requirements_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a"])
    payload = await manifest_tool.centaur_manifest_update(
        task_id="task-1", acceptance_criteria=["a", "b"]
    )
    assert set(payload) == {
        "task_id",
        "target_repo",
        "target_branch",
        "base_sha",
        "pr_base_repo",
        "abandoned_at",
        "repo_key",
        "branch",
        "created",
        "modified",
        "requirements",
        "state",
    }
    assert payload["task_id"] == "task-1"
    assert payload["repo_key"] == REPO_KEY
    assert payload["branch"] == "task-1"
    stored = state.get_requirements(settings.state_db, "task-1")
    assert stored is not None
    assert payload["requirements"] == stored.model_dump()


async def test_manifest_update_requirements_write_is_authoritative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["a"])

    def boom(*_a: object, **_k: object) -> object:
        raise state.StateError("state.db write failed: requirements")

    monkeypatch.setattr(state, "put_requirements", boom)
    with pytest.raises(state.StateError):
        await manifest_tool.centaur_manifest_update(
            task_id="task-1", acceptance_criteria=["a", "b"]
        )


async def test_manifest_update_then_plan_runs_in_revise_mode_on_amended_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.tools import plan as plan_tool
    from centaur.tools._requires import require_requirements

    settings = _settings(tmp_path)
    await _create(settings, monkeypatch, acceptance_criteria=["it spins"])
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            status="approved",
            content=plans.PlanContent(title="t", executive_summary="s", details="d"),
        ),
    )
    await manifest_tool.centaur_manifest_update(
        task_id="task-1", acceptance_criteria=["it spins", "it glows"]
    )
    assert plan_tool._plan_mode(settings, {"task_id": "task-1"}) is plan_tool.PlanMode.REVISE
    req = require_requirements(settings, "task-1")
    assert [(c.name, c.description) for c in req.acceptance_criteria] == [
        ("AC-1", "it spins"),
        ("AC-2", "it glows"),
    ]
    got = await manifest_tool.centaur_manifest_get(task_id="task-1")
    md = got["plan_markdown"]
    assert isinstance(md, str)
    assert "AC-2" in md and "it glows" in md


def test_manifest_update_docstring_documents_the_replan_flow() -> None:
    import inspect

    doc = inspect.getdoc(manifest_tool.centaur_manifest_update) or ""
    assert "centaur_plan" in doc
    assert "revise" in doc.lower()


# --- state field + terminal abandon (keyed by task_id) -------------------------------------------


async def test_manifest_create_reports_new_then_revised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    first = await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    assert first["state"] == "new"
    assert first["task_id"] == "task-1"
    assert first["branch"] == "task-1"  # the task id is the branch, verbatim
    again = await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    assert again["state"] == "revised"
    other = await manifest_tool.centaur_manifest_create(task_id="task-1-api", target_repo=TARGET)
    assert other["state"] == "new"


async def test_manifest_update_reports_revised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(
        task_id="task-1", target_repo=TARGET, acceptance_criteria=["a"]
    )
    payload = await manifest_tool.centaur_manifest_update(
        task_id="task-1", acceptance_criteria=["a", "b"]
    )
    assert payload["state"] == "revised"
    assert payload["task_id"] == "task-1"


async def test_manifest_create_rejects_a_bad_task_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: _settings(tmp_path))
    with pytest.raises(ValueError, match="task_id"):
        await manifest_tool.centaur_manifest_create(task_id="has space", target_repo=TARGET)


def _checkout(settings: Settings, task_id: str = "task-1") -> Path:
    """Fabricate the task's local session checkout dir (abandon must remove it)."""
    path = settings.worktrees_dir / REPO_KEY / task_id
    path.mkdir(parents=True)
    (path / "dirty.txt").write_text("x\n")
    return path


async def test_manifest_abandon_is_a_state_write_and_removes_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    checkout = _checkout(settings)

    payload = await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    assert payload["state"] == "abandoned"
    assert payload["task_id"] == "task-1"
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None and row.abandoned_at != "" and row.abandoned is True
    assert not checkout.exists()


async def test_manifest_abandon_also_removes_the_parent_owned_git_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    checkout = _checkout(settings)
    git_dir = workspace.session_git_dir(settings.gitdirs_dir, REPO_KEY, "task-1")
    git_dir.mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/task-1\n")

    await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    assert not checkout.exists()
    assert not git_dir.exists()


@pytest.mark.parametrize("remote", ["/.", "/.."])
async def test_reserved_legacy_key_can_be_listed_but_cannot_address_session_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote: str
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    row = state.Manifest(task_id="gitdirs", target_repo=remote)
    state.put_manifest(settings.state_db, row)
    assert (await manifest_tool.centaur_manifest_list())["count"] == 1
    for path in (workspace.session_worktree_path, workspace.session_git_dir):
        with pytest.raises(ValueError):
            path(tmp_path, row.repo_key, row.task_id)

    def refuse_cleanup(*args: Any, **kwargs: Any) -> None:
        pytest.fail("attempted cleanup with a reserved key")

    monkeypatch.setattr(workspace.shutil, "rmtree", refuse_cleanup)
    with pytest.raises(ValueError):
        await manifest_tool.centaur_manifest_abandon(task_id=row.task_id)
    stored = state.get_manifest(settings.state_db, row.task_id)
    assert stored is not None and not stored.abandoned


@pytest.mark.parametrize("level", ["root", "repo", "task"])
async def test_manifest_abandon_checks_both_paths_before_removing_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    checkout = _checkout(settings)
    git_dir = settings.gitdirs_dir / REPO_KEY / "task-1"
    link = {"root": settings.gitdirs_dir, "repo": git_dir.parent, "task": git_dir}[level]
    link.parent.mkdir(parents=True, exist_ok=True)
    other = tmp_path / "other" / git_dir.relative_to(link)
    other.mkdir(parents=True)
    (other / "HEAD").write_text("keep")
    link.symlink_to(tmp_path / "other", target_is_directory=True)
    with pytest.raises(workspace.GitError):
        await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    assert (other / "HEAD").read_text() == "keep"
    assert (checkout / "dirty.txt").is_file()
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None and not row.abandoned


def test_cleanup_does_not_follow_a_repo_link_swapped_in_after_validation(tmp_path: Path) -> None:
    root = tmp_path / "gitdirs"
    path = workspace.session_git_dir(root, REPO_KEY, "task-1")
    root.mkdir()
    other = tmp_path / "other" / "task-1"
    other.mkdir(parents=True)
    path.parent.symlink_to(other.parent, target_is_directory=True)
    workspace.remove_session_dir(path)
    assert other.is_dir()


async def test_manifest_abandon_allows_a_symlink_for_configured_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    actual_state = tmp_path / "storage"
    actual_state.mkdir()
    settings.state_dir.symlink_to(actual_state, target_is_directory=True)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    checkout = _checkout(settings)
    await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    assert not checkout.exists()
    assert actual_state.is_dir()


async def test_manifest_abandon_write_failure_fails_the_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)

    def boom(*_a: object, **_k: object) -> object:
        raise state.StateError("state.db write failed (abandon): db down")

    monkeypatch.setattr(state, "abandon_manifest", boom)
    with pytest.raises(state.StateError):
        await manifest_tool.centaur_manifest_abandon(task_id="task-1")


async def test_abandoned_task_reads_abandoned_in_get_and_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    await manifest_tool.centaur_manifest_create(
        task_id="task-2", target_repo="git@github.com:acme/bar.git"
    )
    await manifest_tool.centaur_manifest_abandon(task_id="task-1")

    got = await manifest_tool.centaur_manifest_get(task_id="task-1")
    work_state = got["work_state"]
    assert isinstance(work_state, dict)
    assert work_state["abandoned"] is True
    assert work_state["state"] == "abandoned"

    listed = await manifest_tool.centaur_manifest_list(state_filter="abandoned")
    manifests = listed["manifests"]
    assert isinstance(manifests, list)
    assert [m["task_id"] for m in manifests] == ["task-1"]
    assert manifests[0]["work_state"]["state"] == "abandoned"

    ws = projection.project_for_task(settings, "task-1")
    assert ws.abandoned is True and ws.state == "abandoned"
    assert projection.project_for_task(settings, "task-2").abandoned is False


async def test_second_abandon_is_a_no_op(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    first = state.get_manifest(settings.state_db, "task-1")
    assert first is not None and first.abandoned_at

    again = await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    assert again["state"] == "abandoned"
    second = state.get_manifest(settings.state_db, "task-1")
    assert second is not None and second.abandoned_at == first.abandoned_at


async def test_abandon_fails_while_a_run_holds_the_session_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur import workspace

    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    checkout = _checkout(settings)

    with workspace.session_lock(settings.state_dir / "locks", "task-1"):
        with pytest.raises(workspace.SessionBusyError):
            await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None and row.abandoned is False
    assert checkout.exists()


async def test_abandon_releases_the_session_lock_after_abandoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur import workspace

    settings = _settings(tmp_path)
    monkeypatch.setattr(manifest_tool, "load_settings", lambda: settings)
    await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    checkout = _checkout(settings)
    await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    assert not checkout.exists()
    # The lock taken for the abandon is released on exit.
    with workspace.session_lock(settings.state_dir / "locks", "task-1"):
        pass
    # A second abandon (a no-op on the terminal row) also releases it.
    await manifest_tool.centaur_manifest_abandon(task_id="task-1")
    with workspace.session_lock(settings.state_dir / "locks", "task-1"):
        pass


def _refuse_if_reached(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every tool's run path fail loudly, so only the abandoned gate can satisfy a refusal."""
    from centaur.tools import implement as impl_tool
    from centaur.tools import land as land_tool
    from centaur.tools import plan as plan_tool
    from centaur.tools import verify as verify_tool

    def reached(*_a: object, **_k: object) -> Any:
        raise AssertionError("an abandoned task reached the run path")

    async def areached(*_a: object, **_k: object) -> Any:
        raise AssertionError("an abandoned task reached the run path")

    monkeypatch.setattr(plan_tool, "build_plan_graph", reached)
    monkeypatch.setattr(impl_tool, "_implement_runner", reached)
    monkeypatch.setattr(impl_tool, "build_implement_graph", reached)
    monkeypatch.setattr(verify_tool, "_implement_runner", reached)
    monkeypatch.setattr(verify_tool, "run_verify", areached)
    monkeypatch.setattr(land_tool, "run_land", areached)


async def test_every_mutating_tool_refuses_an_abandoned_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from centaur.tools import implement as impl_tool
    from centaur.tools import land as land_tool
    from centaur.tools import plan as plan_tool
    from centaur.tools import verify as verify_tool

    settings = _settings(tmp_path)
    for mod in (manifest_tool, plan_tool, impl_tool, verify_tool, land_tool):
        monkeypatch.setattr(mod, "load_settings", lambda: settings)
    _refuse_if_reached(monkeypatch)
    await manifest_tool.centaur_manifest_create(
        task_id="task-1", target_repo=TARGET, acceptance_criteria=["it spins"]
    )
    state.put_plan(
        settings.state_db,
        plans.StoredPlan(
            task_id="task-1",
            status="approved",
            content=plans.PlanContent(title="t", executive_summary="s", details="d"),
        ),
    )
    await manifest_tool.centaur_manifest_abandon(task_id="task-1")

    with pytest.raises(ValueError, match="new task id"):
        await manifest_tool.centaur_manifest_create(task_id="task-1", target_repo=TARGET)
    with pytest.raises(ValueError, match="new task id"):
        await manifest_tool.centaur_manifest_update(task_id="task-1", acceptance_criteria=["x"])
    with pytest.raises(ValueError, match="new task id"):
        await plan_tool.centaur_plan(task_id="task-1", context="again")
    with pytest.raises(ValueError, match="new task id"):
        await plan_tool.centaur_plan(task_id="task-1", approve=True)
    with pytest.raises(ValueError, match="new task id"):
        await impl_tool.centaur_implement(task_id="task-1", context="do it")
    with pytest.raises(ValueError, match="new task id"):
        await verify_tool.centaur_verify(task_id="task-1")
    with pytest.raises(ValueError, match="new task id"):
        await land_tool.centaur_land(task_id="task-1")

    # The refusals wrote nothing: the manifest stays abandoned and its requirements unchanged.
    row = state.get_manifest(settings.state_db, "task-1")
    assert row is not None and row.abandoned is True
    req = state.get_requirements(settings.state_db, "task-1")
    assert req is not None
    assert [c.description for c in req.acceptance_criteria] == ["it spins"]
    # Read tools still work on it.
    got = await manifest_tool.centaur_manifest_get(task_id="task-1")
    assert got["task_id"] == "task-1"
