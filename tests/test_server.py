from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from centaur.plans import TASK_ID_DESCRIPTION
from centaur.server import mcp


async def test_tools_are_registered_with_expected_schema() -> None:
    async with Client(mcp) as client:
        tools = {t.name: t for t in await client.list_tools()}
    assert set(tools) == {
        "centaur_plan",
        "centaur_preflight",
        "centaur_implement",
        "centaur_verify",
        "centaur_land",
        "centaur_reflect",
        "centaur_manifest_create",
        "centaur_manifest_get",
        "centaur_manifest_list",
        "centaur_manifest_abandon",
        "centaur_manifest_update",
    }
    reflect = tools["centaur_reflect"].input_schema
    assert set(reflect["properties"]) == {"task_id", "target_repo", "fast"}
    assert set(reflect.get("required", [])) == {"task_id", "target_repo"}
    # Downstream tools are task_id-first: target_repo comes from the manifest.
    landing = tools["centaur_land"].input_schema
    assert set(landing["properties"]) == {"task_id"}
    assert set(landing.get("required", [])) == {"task_id"}
    impl = tools["centaur_implement"].input_schema
    assert set(impl["properties"]) == {
        "task_id",
        "context",
        "rediscover",
    }
    assert set(impl.get("required", [])) == {"task_id"}
    verify = tools["centaur_verify"].input_schema
    assert set(verify["properties"]) == {"task_id", "context", "pr_url"}
    assert set(verify.get("required", [])) == {"task_id"}
    # manifest tools: target_repo survives only at the creation entry point.
    create = tools["centaur_manifest_create"].input_schema
    assert set(create["properties"]) == {
        "task_id",
        "target_repo",
        "target_branch",
        "pr_base_repo",
        "description",
        "acceptance_criteria",
    }
    assert set(create.get("required", [])) == {"task_id", "target_repo"}
    assert set(tools["centaur_manifest_get"].input_schema["properties"]) == {"task_id"}
    assert set(tools["centaur_manifest_list"].input_schema["properties"]) == {
        "repo_key",
        "state_filter",
    }
    assert set(tools["centaur_manifest_abandon"].input_schema["properties"]) == {"task_id"}
    # update amends requirements only: identity (target_repo/target_branch) is immutable.
    update = tools["centaur_manifest_update"].input_schema
    assert set(update["properties"]) == {
        "task_id",
        "description",
        "acceptance_criteria",
        "remove_acceptance_criteria",
    }
    assert set(update.get("required", [])) == {"task_id"}
    schema = tools["centaur_plan"].input_schema
    # task_id-first: task_id is the handle in every mode; mode is chosen at runtime (approve,
    # else revise when a plan row exists, else draft). Plan is not a creation point: no target_repo.
    assert set(schema["properties"]) == {"context", "task_id", "approve"}
    assert schema.get("required", []) == ["task_id"]
    # The injected Context must not leak into the public tool schema.
    assert "ctx" not in schema["properties"]
    # Preflight takes one optional flag: the opt-in live reasoning-effort sentinel.
    pre = tools["centaur_preflight"].input_schema
    assert set(pre["properties"]) == {"check_reasoning"}
    assert pre["properties"]["check_reasoning"]["type"] == "boolean"
    assert pre["properties"]["check_reasoning"].get("default") is False
    assert "check_reasoning" not in pre.get("required", [])


async def test_plan_tool_is_task_enabled() -> None:
    tool = await mcp.get_tool("centaur_plan")
    assert tool is not None
    assert tool.task_config.supports_tasks()


async def test_implement_tool_is_task_enabled() -> None:
    tool = await mcp.get_tool("centaur_implement")
    assert tool is not None
    assert tool.task_config.supports_tasks()


async def test_verify_tool_is_task_enabled() -> None:
    tool = await mcp.get_tool("centaur_verify")
    assert tool is not None
    assert tool.task_config.supports_tasks()


async def test_reflect_tool_is_task_enabled() -> None:
    tool = await mcp.get_tool("centaur_reflect")
    assert tool is not None
    assert tool.task_config.supports_tasks()


# --- no config file: the server still starts; preflight reports it; every other tool fails -------

_NO_CONFIG_CALLS: dict[str, dict[str, object]] = {
    "centaur_manifest_create": {"task_id": "task-1", "target_repo": "git@github.com:acme/foo.git"},
    "centaur_manifest_update": {"task_id": "task-1", "description": "d"},
    "centaur_manifest_get": {"task_id": "task-1"},
    "centaur_manifest_list": {},
    "centaur_manifest_abandon": {"task_id": "task-1"},
    "centaur_plan": {"task_id": "task-1"},
    "centaur_implement": {"task_id": "task-1"},
    "centaur_verify": {"task_id": "task-1"},
    "centaur_land": {"task_id": "task-1"},
    "centaur_reflect": {
        "task_id": "task-1",
        "target_repo": "git@github.com:acme/foo.git",
        "fast": True,
    },
}


@pytest.fixture
def no_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from centaur.config import default_config_path

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    target = default_config_path()
    assert not target.exists()
    return target


async def test_server_starts_and_lists_tools_without_a_config(no_config: Path) -> None:
    async with Client(mcp) as client:
        tools = {t.name for t in await client.list_tools()}
    assert "centaur_preflight" in tools
    assert not no_config.exists()


async def test_preflight_reports_the_missing_config_and_writes_no_file(no_config: Path) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("centaur_preflight", {})
    report = result.structured_content
    assert report is not None
    assert report["ready"] is False
    detail = report["checks"]["config"]["detail"]
    assert report["checks"]["config"]["status"] == "failed"
    assert str(no_config) in detail
    assert "centaur configure" in detail
    assert not no_config.exists()


def test_every_non_preflight_tool_is_covered() -> None:
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert set(_NO_CONFIG_CALLS) == names - {"centaur_preflight"}


@pytest.mark.parametrize("tool", sorted(_NO_CONFIG_CALLS))
async def test_every_other_tool_fails_with_the_missing_config_message(
    no_config: Path, tool: str
) -> None:
    async with Client(mcp) as client:
        with pytest.raises(ToolError) as info:
            await client.call_tool(tool, _NO_CONFIG_CALLS[tool])
    message = str(info.value)
    assert "centaur configure" in message, message
    assert str(no_config) in message, message
    assert not no_config.exists()


async def test_abandon_does_not_report_success_without_a_config(no_config: Path) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "centaur_manifest_abandon", {"task_id": "task-1"}, raise_on_error=False
        )
    assert result.is_error
    assert (result.structured_content or {}).get("state") != "abandoned"


async def test_every_keyed_tool_takes_task_id_with_the_documented_description() -> None:
    # The task_id description is the client-facing contract for the key.
    async with Client(mcp) as client:
        tools = {t.name: t for t in await client.list_tools()}
    keyed = set(_NO_CONFIG_CALLS) - {"centaur_manifest_list"}
    for name in sorted(keyed):
        props = tools[name].input_schema["properties"]
        assert props["task_id"].get("description") == TASK_ID_DESCRIPTION, name
