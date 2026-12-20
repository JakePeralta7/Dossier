"""Auth session response models."""

from __future__ import annotations

from app.api.schemas.common import APIModel


class AuthUserOut(APIModel):
    """Display profile of the signed-in OIDC user (fields may be null)."""

    email: str | None = None
    name: str | None = None
    preferred_username: str | None = None


class AuthSessionOut(APIModel):
    """Public auth probe: whether auth is on and whether this request is valid.

    A Bearer API-token caller is reported as authenticated with its user and a
    null CSRF token (tokens never carry one); cookie sessions, disabled auth
    and unauthenticated probes keep the exact pre-token response shape.
    """

    auth_enabled: bool
    authenticated: bool
    user: AuthUserOut | None = None
    csrf_token: str | None = None


__all__ = ["AuthSessionOut", "AuthUserOut"]
