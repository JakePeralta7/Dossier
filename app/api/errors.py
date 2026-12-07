"""Map domain and registry errors to stable HTTP responses.

Routers never raise ``HTTPException`` for domain failures. They let the service
raise a :class:`~app.core.exceptions.DomainError` and install these handlers on
the application in ``app.main``.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.exceptions import DomainError
from app.core.registry import UnknownRegistration


def _payload(code: str, message: str) -> dict[str, str]:
    return {"code": code, "detail": message}


async def domain_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, DomainError)
    code = type(exc).__name__
    return JSONResponse(status_code=exc.status_code, content=_payload(code, exc.message))


async def unknown_registration_handler(_request: Request, exc: Exception) -> JSONResponse:
    # UnknownRegistration from a user-supplied backend or task name is a 422.
    # The same error while resolving configured settings is a startup failure
    # because startup resolves eagerly and does not go through HTTP.
    assert isinstance(exc, UnknownRegistration)
    return JSONResponse(status_code=422, content=_payload("UnknownRegistration", str(exc)))


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, domain_error_handler)
    app.add_exception_handler(UnknownRegistration, unknown_registration_handler)
