"""OpenAPI enrichment: auth security schemes and honest 401/403 docs.

The application schema is exported for generated clients, so the auth that the
middleware enforces must be visible in the document:

- ``bearerAuth`` - ``Authorization: Bearer dos_...`` API tokens (HTTP only).
- ``cookieAuth`` - the ``dossier_session`` browser session cookie.

Per-operation ``security`` is attached to the new public ``/api/v1``
operations and the new token-management routes only: legacy ``/api``
operations keep their pre-token structure with no newly declared
security requirement (the oasdiff breaking-change gate treats one as
"anonymous access removed"); only two descriptive strings on the
session probe changed. The schemes themselves are declared once in
``components.securitySchemes``, and decorated operations document the 401/403
problem responses the middleware can produce.

This security decoration stays host-owned: the export/select/prune/validate
helpers live in dev tooling, while this runtime app module must stay importable
without dev-only dependencies.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from app.core.auth import SESSION_COOKIE

BEARER_AUTH = "bearerAuth"
COOKIE_AUTH = "cookieAuth"

_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})

#: Public probes: no credential is required (the session probe may carry one).
_PUBLIC_PATHS = frozenset(
    {
        "/health",
        "/readyz",
        "/api/auth/session",
        "/api/auth/oidc/login",
        "/api/auth/oidc/callback",
    }
)
_PUBLIC_PREFIXES = ("/api/setup", "/setup")
#: Session-cookie only: API tokens are refused by the gate.
_SESSION_ONLY_PREFIXES = (
    "/api/settings",
    "/api/auth/tokens",
    "/api/auth/oidc",
    "/api/auth/logout",
)


def security_for(path: str) -> list[dict[str, list[str]]]:
    """The OpenAPI security requirement list for one path."""

    if path in _PUBLIC_PATHS or path.startswith(_PUBLIC_PREFIXES):
        return []
    if path.startswith(_SESSION_ONLY_PREFIXES):
        return [{COOKIE_AUTH: []}]
    if path.startswith("/api/"):
        return [{BEARER_AUTH: []}, {COOKIE_AUTH: []}]
    return []


def _problem_response(description: str) -> dict[str, Any]:
    return {
        "description": description,
        "content": {
            "application/problem+json": {"schema": {"$ref": "#/components/schemas/ErrorOut"}}
        },
    }


def _decorate(schema: dict[str, Any]) -> None:
    components = schema.setdefault("components", {})
    schemes = components.setdefault("securitySchemes", {})
    schemes[BEARER_AUTH] = {
        "type": "http",
        "scheme": "bearer",
        "bearerFormat": "Dossier API token (dos_...)",
        "description": (
            "Scoped API token minted in Settings > API access. HTTP-only; "
            "WebSocket handshakes stay cookie-only."
        ),
    }
    schemes[COOKIE_AUTH] = {
        "type": "apiKey",
        "in": "cookie",
        "name": SESSION_COOKIE,
        "description": "Browser session cookie (mutations also need X-CSRF-Token).",
    }

    for path, item in schema.get("paths", {}).items():
        if not (path.startswith("/api/v1/") or path.startswith("/api/auth/tokens")):
            continue
        requirement = security_for(path)
        for method, operation in item.items():
            if method not in _METHODS or not isinstance(operation, dict):
                continue
            operation["security"] = requirement
            if not requirement:
                continue
            responses = operation.setdefault("responses", {})
            for status, description in (
                (401, "Authentication required"),
                (403, "Forbidden (scope, CSRF or forbidden path family)"),
            ):
                if str(status) not in responses and status not in responses:
                    responses[str(status)] = _problem_response(description)


def install_openapi(app: FastAPI) -> None:
    """Wrap the app schema generator with the auth decoration (cached once)."""

    original = app.openapi

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = original()
        _decorate(schema)
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[method-assign]


__all__ = ["BEARER_AUTH", "COOKIE_AUTH", "install_openapi", "security_for"]
