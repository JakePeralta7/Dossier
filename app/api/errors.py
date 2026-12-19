"""Map exceptions to the one API error envelope.

Routers never raise ``HTTPException`` for domain failures. They let the service
raise a :class:`~app.core.exceptions.DomainError` and install these handlers on
the application in ``app.main``.

Every failure - domain, ``HTTPException``, request validation or a bug - is
answered with the RFC 9457 problem document defined by
:class:`~app.api.schemas.errors.ErrorOut` (``application/problem+json``;
clients also accept ``application/json``):

- ``DomainError``: ``code`` is the exception class name (``ConflictError``,
  ``NotFoundError``, ...) and ``detail`` its message; the exception owns the
  status code.
- ``UnknownRegistration``: 422, code ``UnknownRegistration``.
- ``HTTPException`` (including FastAPI's own 404/405): the original status code
  and headers are preserved, ``code`` is always ``HTTPError`` and ``detail`` is
  the exception's detail (JSON-encoded when it is not a string).
- ``RequestValidationError``: 422, code ``ValidationError``, a fixed summary in
  ``detail`` and one flattened ``errors`` entry per request location.
- Anything else: logged with a traceback server-side and answered with a fixed
  500 body; the exception message never reaches the client.

The canonical members (``type``/``title``/``status``/``detail``/``instance``)
plus ``code``, ``request_id`` and the field-level ``errors`` array are the
whole contract; there is no legacy alias.
"""

from __future__ import annotations

import json
import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import DomainError
from app.core.logging import get_current_request_id
from app.core.registry import UnknownRegistration

logger = logging.getLogger("dossier.api")

#: The canonical error media type; ``application/json`` stays accepted.
PROBLEM_MEDIA_TYPE = "application/problem+json"

# The first ``loc`` item is the request part, not a field the caller sent.
_LOC_PREFIXES = frozenset({"body", "query", "path", "header", "cookie"})


def _title(status: int) -> str:
    """Short human-readable summary for one HTTP status."""

    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Error"


def problem_payload(
    *,
    status: int,
    code: str,
    detail: str,
    instance: str | None = None,
    errors: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """The canonical envelope body shared by handlers and middleware.

    ``instance`` is the request path when one is available; ``request_id`` is
    added only while a correlation id is bound. Field-level failures ride
    only in the canonical ``errors`` array.
    """

    payload: dict[str, Any] = {
        "type": "about:blank",
        "title": _title(status),
        "status": status,
        "detail": detail,
        "code": code,
    }
    if instance:
        payload["instance"] = instance
    request_id = get_current_request_id()
    if request_id:
        payload["request_id"] = request_id
    if errors:
        payload["errors"] = errors
    return payload


def problem_response(
    request: Request,
    *,
    status: int,
    code: str,
    detail: str,
    errors: list[dict[str, str]] | None = None,
) -> JSONResponse:
    """One error response for a request, with the canonical media type."""

    return JSONResponse(
        status_code=status,
        content=problem_payload(
            status=status,
            code=code,
            detail=detail,
            instance=request.url.path,
            errors=errors,
        ),
        media_type=PROBLEM_MEDIA_TYPE,
    )


def _validation_details(exc: RequestValidationError) -> list[dict[str, str]]:
    """Flatten request validation into canonical field entries.

    ``loc`` is ``("body", "items", 0, "name")`` for a nested list item, so the
    prefix is dropped and the key becomes ``items.0.name``. Errors without a
    location (a body that is not an object at all) become ``request``. Every
    entry keeps its validator code.
    """

    errors: list[dict[str, str]] = []
    for error in exc.errors():
        loc = [str(part) for part in error.get("loc", ())]
        if loc and loc[0] in _LOC_PREFIXES:
            loc = loc[1:]
        key = ".".join(loc) or "request"
        message = str(error.get("msg", "invalid value"))
        errors.append(
            {"field": key, "code": str(error.get("type") or "invalid"), "detail": message}
        )
    return errors


async def domain_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, DomainError)
    explicit_code = getattr(exc, "code", None)
    code = explicit_code if isinstance(explicit_code, str) and explicit_code else type(exc).__name__
    return problem_response(request, status=exc.status_code, code=code, detail=exc.message)


async def unknown_registration_handler(request: Request, exc: Exception) -> JSONResponse:
    # UnknownRegistration from a user-supplied backend or task name is a 422.
    # The same error while resolving configured settings is a startup failure
    # because startup resolves eagerly and does not go through HTTP.
    assert isinstance(exc, UnknownRegistration)
    return problem_response(request, status=422, code="UnknownRegistration", detail=str(exc))


async def http_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Normalise every HTTPException to the envelope, keeping status and headers."""

    assert isinstance(exc, StarletteHTTPException)
    if isinstance(exc.detail, str):
        detail = exc.detail
    else:
        try:
            detail = json.dumps(exc.detail, sort_keys=True)
        except TypeError:
            detail = str(exc.detail)
    response = problem_response(request, status=exc.status_code, code="HTTPError", detail=detail)
    if exc.headers:
        response.headers.update(exc.headers)
    return response


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    return problem_response(
        request,
        status=422,
        code="ValidationError",
        detail="request validation failed",
        errors=_validation_details(exc),
    )


async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # The traceback goes to the server log; the response is a fixed body.
    logger.exception("unhandled API error", exc_info=exc)
    return problem_response(
        request, status=500, code="InternalError", detail="internal server error"
    )


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, domain_error_handler)
    app.add_exception_handler(UnknownRegistration, unknown_registration_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, internal_error_handler)
