"""The one error envelope and the OpenAPI error responses shared by routers.

Every non-2xx API response uses :class:`ErrorOut`. Routers document only the
statuses a route can really produce by passing ``responses=errors(...)``; the
handlers in :mod:`app.api.errors` are what actually builds the payload.
"""

from __future__ import annotations

from typing import Any

from app.api.schemas.common import APIModel


class ErrorOut(APIModel):
    """One error shape for every failing API response.

    ``code`` is a stable machine-readable identifier (the domain exception's
    class name, ``ValidationError``, ``HTTPError`` or ``InternalError``),
    ``detail`` a human message, and ``fields`` - validation failures only -
    maps a request location such as ``title`` or ``items.0.name`` to the first
    message reported there.
    """

    code: str
    detail: str
    fields: dict[str, str] | None = None


COMMON_ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorOut, "description": "Bad request"},
    401: {"model": ErrorOut, "description": "Missing or invalid capability token"},
    403: {"model": ErrorOut, "description": "Forbidden"},
    404: {"model": ErrorOut, "description": "Resource not found"},
    409: {"model": ErrorOut, "description": "Conflicting state"},
    413: {"model": ErrorOut, "description": "Uploaded payload exceeds a size cap"},
    415: {"model": ErrorOut, "description": "Unsupported media type or content"},
    416: {"model": ErrorOut, "description": "Requested byte range not satisfiable"},
    422: {"model": ErrorOut, "description": "Request validation or domain rule failed"},
    428: {"model": ErrorOut, "description": "A required precondition header is missing"},
    502: {"model": ErrorOut, "description": "Upstream provider unavailable"},
    503: {"model": ErrorOut, "description": "A required service is unavailable"},
}


def errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """The documented error responses for one route, taken from COMMON_ERRORS."""

    return {status: COMMON_ERRORS[status] for status in statuses}


__all__ = ["COMMON_ERRORS", "ErrorOut", "errors"]
