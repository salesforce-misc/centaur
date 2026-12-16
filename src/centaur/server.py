"""FastMCP interface. Each factory stage is one tool; stages compose at the MCP layer.

``centaur_plan``, ``centaur_implement``, ``centaur_verify`` and ``centaur_reflect`` are registered
with ``task=True`` and the SEP-2663 tasks extension, so a tasks-capable client (e.g. pi via
``pi-mcp-adapter``, or Claude) runs them as background tasks and is not bound by the client's
per-request timeout. Clients without the tasks capability fall through to synchronous execution
unchanged. The Docket backend defaults to ``memory://`` (in-process), so no external broker is
required for this local stdio server.

When ``[observability]`` is enabled, sandboxed agent turns export their traces over OTLP/HTTP to a
local Phoenix the operator runs (centaur does not start it).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastmcp import FastMCP
from fastmcp_tasks import TasksExtension

from centaur.config import SERVER_NAME, ConfigError, load_settings
from centaur.observability import start_observability
from centaur.tools.implement import centaur_implement
from centaur.tools.land import centaur_land
from centaur.tools.manifest import (
    centaur_manifest_abandon,
    centaur_manifest_create,
    centaur_manifest_get,
    centaur_manifest_list,
    centaur_manifest_update,
)
from centaur.tools.plan import centaur_plan
from centaur.tools.preflight import centaur_preflight
from centaur.tools.reflect import centaur_reflect
from centaur.tools.verify import centaur_verify


@asynccontextmanager
async def _lifespan(_server: FastMCP) -> AsyncIterator[None]:
    handle = None
    try:
        handle = start_observability(load_settings())
    except ConfigError:
        # Deliberate: a missing/invalid config must NOT stop the server starting — most MCP
        # clients would show only an opaque "failed to connect". Instead centaur_preflight reports
        # not-ready with the message and every other tool fails with it. Observability is
        # best-effort, so startup is never blocked on it.
        handle = None
    try:
        yield
    finally:
        if handle is not None:
            handle.close()


mcp = FastMCP(SERVER_NAME, lifespan=_lifespan)
mcp.add_extension(TasksExtension())

mcp.tool(centaur_preflight)
mcp.tool(centaur_manifest_create)
mcp.tool(centaur_manifest_update)
mcp.tool(centaur_manifest_get)
mcp.tool(centaur_manifest_list)
mcp.tool(centaur_manifest_abandon)
mcp.tool(centaur_plan, task=True)
mcp.tool(centaur_implement, task=True)
mcp.tool(centaur_verify, task=True)
mcp.tool(centaur_land)
mcp.tool(centaur_reflect, task=True)


def main() -> None:
    mcp.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
