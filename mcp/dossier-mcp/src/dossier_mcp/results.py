"""Typed result envelopes returned by the tool helpers.

Returning TypedDicts instead of dict[str, Any] lets the MCP SDK publish a real
outputSchema and validate structuredContent.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict

from pydantic import BaseModel


class ListResult(TypedDict):
    """Uniform envelope for a page of a paginated list tool."""

    items: list[Any]
    total: int | None
    returned_count: int
    has_more: bool
    next_offset: int | None
    query_id: str


class ArrayResult(TypedDict):
    """Envelope for a bare-array endpoint, capped by DOSSIER_MAX_ROWS."""

    items: list[Any]
    total_count: int
    returned_count: int
    truncated: bool


class DeletedResult(TypedDict):
    """Envelope for delete operations."""

    deleted: bool
    status: int


class SuccessResult(TypedDict):
    """Envelope for writes that return no JSON body."""

    success: bool
    status: int


def json_value(data: Any) -> Any:
    """Convert a dossier-client payload to plain JSON data.

    Pydantic wire models (pages included) are dumped with
    ``model_dump(mode="json")``; mappings are copied as plain dicts; tuples of
    models (bare-array responses) become lists; scalars and None pass through.
    """
    if isinstance(data, BaseModel):
        return data.model_dump(mode="json")
    if isinstance(data, Mapping):
        return dict(data)
    if isinstance(data, (list, tuple)):
        return [json_value(item) for item in data]
    return data


def object_value(data: Any) -> dict[str, Any]:
    """Return a JSON object payload or fail with a coded input error."""
    value = json_value(data)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object from the Dossier API")
    return value


def list_result(
    rows: list[Any],
    *,
    offset: int,
    limit: int,
    total: int | None,
    query_id: str,
) -> ListResult:
    """Trim the probe row and build the standard pagination envelope."""
    has_more = len(rows) > limit or (total is not None and offset + min(len(rows), limit) < total)
    items = rows[:limit]
    return {
        "items": items,
        "total": total,
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "query_id": query_id,
    }


def array_result(rows: list[Any], *, max_rows: int) -> ArrayResult:
    """Cap a bare-array payload and report whether rows were dropped."""
    return {
        "items": rows[:max_rows],
        "total_count": len(rows),
        "returned_count": min(len(rows), max_rows),
        "truncated": len(rows) > max_rows,
    }


__all__ = [
    "ArrayResult",
    "DeletedResult",
    "ListResult",
    "SuccessResult",
    "array_result",
    "json_value",
    "list_result",
    "object_value",
]
