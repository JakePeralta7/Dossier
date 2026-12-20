"""dossier-mcp entrypoint: settings, wiring, logging and stdio startup.

Configuration comes exclusively from environment variables; a single HTTP
client serves the process. Read tools register at import; write tools register
only after settings are loaded, only when the process is not read-only and
only when a token is configured.
"""

from __future__ import annotations

import logging
import sys
from typing import NoReturn

from dossier_client.errors import DossierClientError

from dossier_mcp import runtime
from dossier_mcp._version import __version__
from dossier_mcp.client import DossierMcpClient
from dossier_mcp.settings import Settings, load_settings

logger = logging.getLogger(__name__)


def register_helpers(read_only: bool) -> None:
    """Apply runtime flags and register write tools unless read-only.

    Read tools register when dossier_mcp.helpers is imported. This function is
    deliberately separate from module import so DOSSIER_READ_ONLY takes effect
    before any write tool reaches the MCP registry.
    """
    runtime.set_read_only(read_only)
    if not read_only:
        from dossier_mcp import helpers

        helpers.register_writes()


def _configure_logging() -> None:
    """Install the documented stderr format and correlation filter.

    ``force=True`` is required: importing the MCP SDK installs a root handler
    with a bare ``%(message)s`` formatter, and ``basicConfig`` is otherwise a
    no-op. Replacing it makes the format, level and filter below effective.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(runtime._CorrelationFilter())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s [%(correlation_id)s] %(message)s",
        handlers=[handler],
        force=True,
    )


def _fail(message: str) -> NoReturn:
    """Report a configuration error on stderr and exit without touching stdout."""
    print(f"dossier-mcp: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    """Wire the client and run the stdio MCP server."""
    try:
        settings: Settings = load_settings()
    except RuntimeError as exc:
        _fail(str(exc))

    runtime.set_read_only(settings.read_only)
    runtime.set_max_rows(settings.max_rows)
    runtime.set_secrets(
        (settings.api_token.get_secret_value(),) if settings.token_configured else ()
    )
    _configure_logging()

    try:
        client = DossierMcpClient(settings)
    except DossierClientError as exc:
        _fail(f"invalid Dossier configuration: {exc}")
    runtime.set_client(client)
    try:
        register_helpers(settings.read_only)
        logger.info(
            "server_start",
            extra={
                "correlation_id": "init",
                "version": __version__,
                "read_only": settings.read_only,
                "token_configured": settings.token_configured,
                "max_rows": settings.max_rows,
            },
        )
        runtime.mcp.run(transport="stdio")
    finally:
        client.close()
        runtime.set_client(None)


# Importing the helper package registers every read tool (and defines the
# write-tool registration functions). It imports runtime, not this module, so
# there is no import cycle.
from dossier_mcp import helpers  # noqa: E402,F401

if __name__ == "__main__":
    main()
