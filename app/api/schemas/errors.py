"""The one error envelope and the OpenAPI error responses shared by routers.

Every non-2xx API response uses :class:`ErrorOut`, an RFC 9457 problem
document (``application/problem+json``, with ``application/json`` still
accepted by clients) extended with Dossier's stable ``code``. Routers document
only the statuses a route can really produce by passing ``responses=errors(...)``;
the handlers in :mod:`app.api.errors` are what actually builds the payload
through the shared ``quoin-web`` problem helpers. The OpenAPI models and
``errors(...)`` builder stay host-owned because their names, schemas and
descriptions are Dossier's public contract (``quoin-web``'s ``ProblemDetail``
is a differently shaped generic model, not this schema).
"""

from __future__ import annotations

from typing import Any

from quoin_web.problems import DEFAULT_PROBLEM_TYPE, PROBLEM_MEDIA_TYPE

from app.api.schemas.common import APIModel


class FieldErrorOut(APIModel):
    """One field-level failure inside the canonical envelope.

    ``field`` is the request location (``title``, ``items.0.name``),
    ``code`` the validator's machine code (``missing``, ``string_type``, or
    the envelope code when only a message exists) and ``detail`` the
    human-readable message.
    """

    field: str
    code: str
    detail: str


class ErrorOut(APIModel):
    """One error shape for every failing API response.

    Canonical RFC 9457 members (``type``/``title``/``status``/``detail``/
    ``instance``) are authoritative, plus:

    - ``code``: a stable machine-readable identifier (the domain
      exception's class name, ``ValidationError``, ``HTTPError`` or
      ``InternalError``).
    - ``request_id``: the request's correlation id when one is bound.
    - ``errors``: field-level failures (validation and settings errors).
    """

    type: str = DEFAULT_PROBLEM_TYPE
    title: str
    status: int
    detail: str
    instance: str | None = None
    code: str
    request_id: str | None = None
    errors: list[FieldErrorOut] | None = None


def _error_response(description: str) -> dict[str, Any]:
    """One documented error response under both accepted media types.

    The ``model`` makes FastAPI emit the ``application/json`` schema and
    register ``ErrorOut`` in ``components.schemas``; the explicit
    ``application/problem+json`` entry documents the canonical media type the
    API actually sends.
    """

    return {
        "model": ErrorOut,
        "description": description,
        "content": {
            PROBLEM_MEDIA_TYPE: {
                "schema": {"$ref": "#/components/schemas/ErrorOut"},
            },
        },
    }


COMMON_ERRORS: dict[int | str, dict[str, Any]] = {
    400: _error_response("Bad request"),
    401: _error_response("Missing or invalid capability token"),
    403: _error_response("Forbidden"),
    404: _error_response("Resource not found"),
    409: _error_response("Conflicting state"),
    413: _error_response("Uploaded payload exceeds a size cap"),
    415: _error_response("Unsupported media type or content"),
    416: _error_response("Requested byte range not satisfiable"),
    422: _error_response("Request validation or domain rule failed"),
    428: _error_response("A required precondition header is missing"),
    502: _error_response("Upstream provider unavailable"),
    503: _error_response("A required service is unavailable"),
}


def errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """The documented error responses for one route, taken from COMMON_ERRORS."""

    return {status: COMMON_ERRORS[status] for status in statuses}


__all__ = ["COMMON_ERRORS", "ErrorOut", "FieldErrorOut", "errors"]
