"""Auth session response models."""

from __future__ import annotations

from app.api.schemas.common import APIModel


class AuthUserOut(APIModel):
    """Display profile of the signed-in OIDC user (fields may be null)."""

    email: str | None = None
    name: str | None = None
    preferred_username: str | None = None


class AuthSessionOut(APIModel):
    """Public auth probe: whether auth is on and whether this session is valid."""

    auth_enabled: bool
    authenticated: bool
    user: AuthUserOut | None = None
    csrf_token: str | None = None


__all__ = ["AuthSessionOut", "AuthUserOut"]
