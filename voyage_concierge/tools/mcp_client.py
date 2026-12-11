"""MCP toolset adapter connecting ADK agents to the synthetic travel catalog MCP server."""

from __future__ import annotations

import sys
from pathlib import Path

from google.adk.tools.mcp_tool import McpToolset, StdioConnectionParams
from mcp import StdioServerParameters


def build_travel_catalog_mcp_toolset(
    tool_filter: list[str] | None = None,
    timeout: float = 10.0,
) -> McpToolset:
    """Create an ADK McpToolset connected over stdio to the local synthetic MCP server.

    This demonstrates standardized Model Context Protocol (MCP) tool discovery
    with explicit tool filtering and bounded timeouts.
    """
    server_script = (
        Path(__file__).resolve().parent.parent / "mcp_server" / "travel_catalog_server.py"
    )
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=[str(server_script)],
            ),
            timeout=timeout,
        ),
        tool_filter=tool_filter,
    )
