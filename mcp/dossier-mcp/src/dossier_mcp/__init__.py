"""dossier-mcp: an MCP server (stdio) for the Dossier REST API."""

from __future__ import annotations

from dossier_mcp._version import __version__
from dossier_mcp.server import main

__all__ = ["__version__", "main"]
