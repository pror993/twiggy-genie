"""Streamable HTTP MCP transport mounted at /mcp."""

from app.mcp.server import create_mcp_app

__all__ = ["create_mcp_app"]
