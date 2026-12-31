"""Map exceptions to the one API error envelope.

Routers never raise ``HTTPException`` for domain failures. They let the service
raise a :class:`~app.core.exceptions.DomainError` and install these handlers on
the application in ``app.main``.

Every failure - domain, ``HTTPException``, request validation or a bug - is
answered with the RFC 9457 problem document defined by
:class:`~app.api.schemas.errors.ErrorOut` (``application/problem+json``;
clients also accept ``application/json``). The envelope construction,
validation flattening and FastAPI response helper come from ``quoin-web``;
Dossier keeps its error codes/statuses, OpenAPI models, request-id carrier,
validation location policy, logging and safe-500 behavior here:

- ``DomainError``: ``code`` is the exception class name (``ConflictError``,
  ``NotFoundError``, ...) and ``detail`` its message; the exception owns the
  status code.
- ``UnknownRegistration``: 422, code ``UnknownRegistration``.
- ``HTTPException`` (including FastAPI's own 404/405): the original status code
  and headers are preserved, ``code`` is always ``HTTPError`` and ``detail`` is
  the exception's detail (JSON-encoded when it is not a string).
- ``RequestValidationError``: 422, code ``ValidationError``, a fixed summary in
  ``detail`` and one flattened ``errors`` entry per request location.
  Flattening uses quoin-web's safe validation policy: allowlisted static
  Pydantic messages pass through credential redaction, parsing/custom-validator
  details collapse to the generic ``invalid value``, non-identifier location
  segments (map keys and header aliases such as ``If-Match``) become ``<key>``
  and extra-forbidden keys ``<extra>``.
- Anything else: logged with a traceback server-side and answered with a fixed
  500 body; the exception message never reaches the client.

The canonical members (``type``/``title``/``status``/``detail``/``instance``)
plus ``code``, ``request_id`` and the field-level ``errors`` array are the
whole contract; there is no legacy alias.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from quoin_web import PROBLEM_MEDIA_TYPE as PROBLEM_MEDIA_TYPE
from quoin_web.fastapi import FastAPIProblemConfig
from quoin_web.fastapi import problem_response as shared_problem_response
from quoin_web.problems import LocationPolicy, ProblemPolicy, flatten_validation_error
from quoin_web.problems import problem_payload as shared_problem_payload
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import DomainError
from app.core.logging import get_current_request_id
from app.core.registry import UnknownRegistration

logger = logging.getLogger("dossier.api")


def _host_request_id() -> str | None:
    """Dossier's bound id from app.core.logging until the request-id migration."""

    return get_current_request_id() or None


def _host_request_id_for_request(_request: Request) -> str | None:
    return _host_request_id()


_PROBLEM_POLICY = ProblemPolicy(request_id_provider=_host_request_id)

# Keep Dossier's historical validation fallbacks (`request` for a non-object
# body and the lowercase generic detail); quoin-web supplies the safe
# allowlist/redaction/sanitization policy.
_VALIDATION_LOCATION_POLICY = LocationPolicy(
    fallback_field="request",
    default_detail="invalid value",
)

_PROBLEM_CONFIG = FastAPIProblemConfig(request_id_provider=_host_request_id_for_request)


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
    only in the canonical ``errors`` array. Delegates envelope construction to
    ``quoin-web`` with Dossier's request-id policy.
    """

    return shared_problem_payload(
        status=status,
        code=code,
        detail=detail,
        instance=instance,
        errors=errors,
        policy=_PROBLEM_POLICY,
    )


def problem_response(
    request: Request,
    *,
    status: int,
    code: str,
    detail: str,
    errors: list[dict[str, str]] | None = None,
) -> JSONResponse:
    """One error response for a request, with the canonical media type.

    Delegates to ``quoin-web``'s FastAPI response helper with Dossier's
    request-id policy.
    """

    return shared_problem_response(
        request,
        status=status,
        code=code,
        detail=detail,
        errors=errors,
        config=_PROBLEM_CONFIG,
    )


def _validation_details(exc: RequestValidationError) -> list[dict[str, str]]:
    """Flatten request validation into canonical field entries.

    ``loc`` is ``("body", "items", 0, "name")`` for a nested list item, so the
    prefix is dropped and the key becomes ``items.0.name``. Errors without a
    location (a body that is not an object at all) become ``request``. Every
    entry keeps its validator code; quoin-web's safe location/detail policy
    redacts or collapses submitted input and replaces non-identifier location
    segments (map keys and header aliases such as ``If-Match``) with ``<key>``.
    """

    return flatten_validation_error(exc, location_policy=_VALIDATION_LOCATION_POLICY)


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
    """Install Dossier's host handlers (rendered through quoin-web helpers)."""

    app.add_exception_handler(DomainError, domain_error_handler)
    app.add_exception_handler(UnknownRegistration, unknown_registration_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, internal_error_handler)
