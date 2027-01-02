"""The only place dossier-mcp talks HTTP.

The facade owns one synchronous ``dossier_client.DossierClient`` built from
environment settings and restricted to the MCP operation table: even a direct
``execute`` call cannot resolve an operation the MCP does not expose. Transport,
retries, plugins and the RFC 9457 error hierarchy are the client's; this module
adds the MCP's read-only gate, the coded error mapping and the operation table
check.
"""

from __future__ import annotations

from collections.abc import Mapping

from dossier_client import DossierClient, OperationResult, Timeout
from dossier_client.errors import DossierClientError
from dossier_client.plugins.base import BodyValue, QueryValue
from dossier_client.registry import SAFE_METHODS
from dossier_client.transport import SyncTransport

from dossier_mcp import operations, runtime
from dossier_mcp.plugins import ReadOnlyGuard
from dossier_mcp.settings import Settings

__all__ = ["DossierMcpClient"]


class DossierMcpClient:
    """MCP facade over the shared dossier-client package."""

    def __init__(self, settings: Settings, *, transport: SyncTransport | None = None) -> None:
        self._settings = settings
        token_value = settings.api_token.get_secret_value()
        self._secrets: tuple[str, ...] = (token_value,) if token_value else ()
        timeout = settings.timeout
        self._client = DossierClient(
            settings.url,
            token=settings.api_token if settings.token_configured else None,
            timeout=Timeout(
                connect=min(5.0, timeout),
                read=timeout,
                write=min(10.0, timeout),
                pool=min(5.0, timeout),
            ),
            plugins=[ReadOnlyGuard()],
            registry=operations.mcp_registry(),
            read_only=settings.read_only,
            transport=transport,
            # Private-network/HTTP access is an explicit operator opt-in
            # (default false). The URL guard still pins every request to the
            # configured origin regardless of either flag.
            allow_insecure_http=settings.allow_insecure_http,
            allow_private_network=settings.allow_private_network,
        )

    @property
    def secrets(self) -> tuple[str, ...]:
        """Secret values to redact (the token itself is never exposed)."""
        return self._secrets

    def execute(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, object] | None = None,
        query: Mapping[str, QueryValue] | None = None,
        body: BodyValue = None,
    ) -> OperationResult:
        """Run one operation from the MCP table through the client."""
        try:
            operation = operations.get(operation_id)
            if operation.method not in SAFE_METHODS:
                runtime.ensure_writes_allowed()
            return self._client.execute(
                operation_id,
                path_params=path_params,
                query=query,
                body=body,
            )
        except DossierClientError as exc:
            raise runtime.error_from_client(exc, secrets=self._secrets) from exc

    def close(self) -> None:
        """Close the underlying transport."""
        self._client.close()
