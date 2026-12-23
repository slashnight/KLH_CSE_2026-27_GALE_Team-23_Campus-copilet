"""MCP-style campus connector package for live university websites and portals."""

from app.mcp.campus_connectors import (
    MCP_TOOL_DEFINITIONS,
    MCPToolResult,
    call_mcp_tool,
    detect_mcp_tool,
    list_mcp_tools,
    search_all_mcp_sources,
)

__all__ = [
    "MCP_TOOL_DEFINITIONS",
    "MCPToolResult",
    "call_mcp_tool",
    "detect_mcp_tool",
    "list_mcp_tools",
    "search_all_mcp_sources",
]
