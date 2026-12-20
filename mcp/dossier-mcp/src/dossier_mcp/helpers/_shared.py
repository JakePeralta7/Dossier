"""Small helpers shared by the domain tool modules."""

from __future__ import annotations

from typing import Any

from dossier_client import OperationResult

from dossier_mcp import runtime
from dossier_mcp.client import DossierMcpClient
from dossier_mcp.results import (
    ArrayResult,
    DeletedResult,
    ListResult,
    SuccessResult,
    array_result,
    json_value,
    list_result,
)

__all__ = ["MAX_PAGE_ROWS", "array", "deleted", "execute", "one", "paged", "success", "write"]

#: Dossier validates list limits with le=500; the probe row costs one, so the
#: effective page size stays below the API maximum even when the operator sets
#: a larger DOSSIER_MAX_ROWS.
MAX_PAGE_ROWS = 500 - 1


def execute(
    client: DossierMcpClient,
    operation_id: str,
    *,
    path_params: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
    body: Any = None,
) -> OperationResult:
    """Run one operation from the MCP table through the facade."""
    return client.execute(operation_id, path_params=path_params, query=query, body=body)


def _payload(result: OperationResult) -> Any:
    return json_value(result.data)


def _rows(value: Any) -> list[Any]:
    """Extract rows from a page envelope, an Items envelope or a bare array."""
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("items", "data"):
            if isinstance(value.get(key), list):
                return list(value[key])
    raise ValueError("expected a list envelope from the Dossier API")


def one(
    client: DossierMcpClient,
    operation_id: str,
    *,
    path_params: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch a single JSON object."""
    payload = _payload(execute(client, operation_id, path_params=path_params, query=query))
    if not isinstance(payload, dict):
        raise ValueError(f"{operation_id}: expected a JSON object from the Dossier API")
    return payload


def paged(
    client: DossierMcpClient,
    operation_id: str,
    *,
    path_params: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
    limit: int = 50,
    offset: int = 0,
) -> ListResult:
    """Fetch one page plus a probe row and return the standard envelope.

    ``limit`` is clamped to DOSSIER_MAX_ROWS and to MAX_PAGE_ROWS; the request
    asks for one extra row so ``has_more`` stays reliable even if the server
    omits ``total``.
    """
    capped = min(limit, runtime.get_max_rows(), MAX_PAGE_ROWS)
    merged = {key: value for key, value in (query or {}).items() if value is not None}
    merged["limit"] = capped + 1
    merged["offset"] = offset
    payload = _payload(execute(client, operation_id, path_params=path_params, query=merged))
    rows = _rows(payload)
    total = payload.get("total") if isinstance(payload, dict) else None
    if not isinstance(total, int) or isinstance(total, bool):
        total = None
    return list_result(
        rows,
        offset=offset,
        limit=capped,
        total=total,
        query_id=runtime.current_query_id(),
    )


def array(
    client: DossierMcpClient,
    operation_id: str,
    *,
    path_params: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
) -> ArrayResult:
    """Fetch a bare-array payload, capped by DOSSIER_MAX_ROWS."""
    payload = _payload(execute(client, operation_id, path_params=path_params, query=query))
    return array_result(_rows(payload), max_rows=runtime.get_max_rows())


def write(
    client: DossierMcpClient,
    operation_id: str,
    *,
    path_params: dict[str, Any] | None = None,
    body: Any = None,
) -> dict[str, Any]:
    """Perform a mutation and normalize an empty body into a success envelope."""
    result = execute(client, operation_id, path_params=path_params, body=body)
    payload = _payload(result)
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, list):
        return {"items": payload}
    return {"success": True, "status": result.status}


def deleted(
    client: DossierMcpClient,
    operation_id: str,
    *,
    path_params: dict[str, Any] | None = None,
) -> DeletedResult:
    """Perform a delete and return the standard deletion envelope."""
    result = execute(client, operation_id, path_params=path_params)
    return {"deleted": True, "status": result.status}


def success(
    client: DossierMcpClient,
    operation_id: str,
    *,
    path_params: dict[str, Any] | None = None,
) -> SuccessResult:
    """Perform a write whose response body is not needed."""
    result = execute(client, operation_id, path_params=path_params)
    return {"success": True, "status": result.status}
