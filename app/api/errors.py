"""Map exceptions to the one API error envelope.

Routers never raise ``HTTPException`` for domain failures. They let the service
raise a :class:`~app.core.exceptions.DomainError` and install these handlers on
the application in ``app.main``.

Every failure - domain, ``HTTPException``, request validation or a bug - is
answered with :class:`~app.api.schemas.errors.ErrorOut`:

- ``DomainError``: ``code`` is the exception class name (``ConflictError``,
  ``NotFoundError``, ...) and ``detail`` its message; the exception owns the
  status code.
- ``UnknownRegistration``: 422, code ``UnknownRegistration``.
- ``HTTPException`` (including FastAPI's own 404/405): the original status code
  and headers are preserved, ``code`` is always ``HTTPError`` and ``detail`` is
  the exception's detail (JSON-encoded when it is not a string).
- ``RequestValidationError``: 422, code ``ValidationError``, a fixed summary in
  ``detail`` and one flattened ``fields`` entry per request location.
- Anything else: logged with a traceback server-side and answered with a fixed
  500 body; the exception message never reaches the client.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import DomainError
from app.core.registry import UnknownRegistration

logger = logging.getLogger("dossier.api")

# The first ``loc`` item is the request part, not a field the caller sent.
_LOC_PREFIXES = frozenset({"body", "query", "path", "header", "cookie"})


def _payload(code: str, message: str, fields: dict[str, str] | None = None) -> dict[str, Any]:
    """The envelope; ``fields`` is omitted (not null) when there is nothing to add."""

    payload: dict[str, Any] = {"code": code, "detail": message}
    if fields:
        payload["fields"] = fields
    return payload


def _flatten_validation(exc: RequestValidationError) -> dict[str, str]:
    """One dotted field key per error, keeping the first message per field.

    ``loc`` is ``("body", "items", 0, "name")`` for a nested list item, so the
    prefix is dropped and the key becomes ``items.0.name``. Errors without a
    location (a body that is not an object at all) become ``request``.
    """

    fields: dict[str, str] = {}
    for error in exc.errors():
        loc = [str(part) for part in error.get("loc", ())]
        if loc and loc[0] in _LOC_PREFIXES:
            loc = loc[1:]
        key = ".".join(loc) or "request"
        fields.setdefault(key, str(error.get("msg", "invalid value")))
    return fields


async def domain_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, DomainError)
    explicit_code = getattr(exc, "code", None)
    code = explicit_code if isinstance(explicit_code, str) and explicit_code else type(exc).__name__
    return JSONResponse(status_code=exc.status_code, content=_payload(code, exc.message))


async def unknown_registration_handler(_request: Request, exc: Exception) -> JSONResponse:
    # UnknownRegistration from a user-supplied backend or task name is a 422.
    # The same error while resolving configured settings is a startup failure
    # because startup resolves eagerly and does not go through HTTP.
    assert isinstance(exc, UnknownRegistration)
    return JSONResponse(status_code=422, content=_payload("UnknownRegistration", str(exc)))


async def http_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Normalise every HTTPException to the envelope, keeping status and headers."""

    assert isinstance(exc, StarletteHTTPException)
    if isinstance(exc.detail, str):
        detail = exc.detail
    else:
        try:
            detail = json.dumps(exc.detail, sort_keys=True)
        except TypeError:
            detail = str(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content=_payload("HTTPError", detail),
        headers=exc.headers,
    )


async def validation_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    return JSONResponse(
        status_code=422,
        content=_payload("ValidationError", "request validation failed", _flatten_validation(exc)),
    )


async def internal_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    # The traceback goes to the server log; the response is a fixed body.
    logger.exception("unhandled API error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"code": "InternalError", "detail": "internal server error"},
    )


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, domain_error_handler)
    app.add_exception_handler(UnknownRegistration, unknown_registration_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, internal_error_handler)
