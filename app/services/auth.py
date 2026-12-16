"""Auth use cases: OIDC user provisioning and session lifecycle.

Framework-free: no FastAPI/HTTP types and no raw tokens logged. The service
owns the transaction boundary and returns plain dataclasses so the API layer
can shape cookies/responses without re-loading ORM state.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.core.auth import (
    SESSION_IDLE_SECONDS,
    SESSION_MAX_SECONDS,
    SESSION_TOUCH_SECONDS,
    hash_session_token,
    new_csrf_token,
    new_session_token,
)
from app.core.exceptions import InvalidOperationError
from app.models.auth import AuthUser
from app.repositories.auth import AuthSessionRepository, AuthUserRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService

_IDLE = timedelta(seconds=SESSION_IDLE_SECONDS)
_MAX = timedelta(seconds=SESSION_MAX_SECONDS)
_TOUCH = timedelta(seconds=SESSION_TOUCH_SECONDS)


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class AuthUserView:
    id: UUID
    email: str | None
    name: str | None
    preferred_username: str | None


@dataclass(frozen=True, slots=True)
class LoginResult:
    """A freshly created session; ``session_token`` is returned only here."""

    session_token: str
    csrf_token: str
    user: AuthUserView
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class ResolvedSession:
    token_hash: str
    csrf_token: str
    user: AuthUserView
    created_at: datetime
    last_seen_at: datetime
    expires_at: datetime


def _profile_claim(claims: Mapping[str, Any], name: str) -> str | None:
    value = claims.get(name)
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _user_view(user: AuthUser) -> AuthUserView:
    return AuthUserView(
        id=user.id,
        email=user.email,
        name=user.name,
        preferred_username=user.preferred_username,
    )


class AuthService(BaseService):
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__(uow)
        self._clock = clock or _utcnow

    async def login_complete(
        self,
        issuer: str,
        subject: str,
        claims: Mapping[str, Any],
    ) -> LoginResult:
        """Upsert the OIDC user, then create a fresh session and CSRF token."""

        if not isinstance(issuer, str) or not issuer.strip():
            raise InvalidOperationError("OIDC issuer must not be empty")
        if not isinstance(subject, str) or not subject.strip():
            raise InvalidOperationError("OIDC subject must not be empty")
        profile = {
            "email": _profile_claim(claims, "email"),
            "name": _profile_claim(claims, "name"),
            "preferred_username": _profile_claim(claims, "preferred_username"),
        }
        now = self._clock()
        raw_token = new_session_token()
        csrf_token = new_csrf_token()
        expires_at = min(now + _IDLE, now + _MAX)
        async with self._uow.transaction():
            user = await self._upsert_user(issuer, subject, profile)
            await self._uow.repo(AuthSessionRepository).create(
                user_id=user.id,
                token_hash=hash_session_token(raw_token),
                csrf_token=csrf_token,
                created_at=now,
                expires_at=expires_at,
            )
        return LoginResult(
            session_token=raw_token,
            csrf_token=csrf_token,
            user=_user_view(user),
            expires_at=expires_at,
        )

    async def _upsert_user(
        self,
        issuer: str,
        subject: str,
        profile: Mapping[str, str | None],
    ) -> AuthUser:
        users = self._uow.repo(AuthUserRepository)
        existing = await users.find_by_identity(issuer, subject)
        if existing is None:
            try:
                async with self._uow.transaction():
                    return await users.add(
                        AuthUser(
                            oidc_issuer=issuer,
                            oidc_subject=subject,
                            email=profile["email"],
                            name=profile["name"],
                            preferred_username=profile["preferred_username"],
                        )
                    )
            except IntegrityError:
                # Concurrent first login won the unique (issuer, subject) race:
                # the savepoint is rolled back, so re-read and update the winner.
                existing = await users.require_by_identity(issuer, subject)
        existing.email = profile["email"]
        existing.name = profile["name"]
        existing.preferred_username = profile["preferred_username"]
        await self._uow.session.flush()
        return existing

    async def resolve_session(self, raw_cookie_token: str | None) -> ResolvedSession | None:
        """Resolve a raw cookie token, enforcing idle/absolute expiry.

        Valid sessions refresh ``last_seen_at``/``expires_at`` at most once per
        touch window; expired or unknown tokens resolve to None and never
        extend any row.
        """

        if not isinstance(raw_cookie_token, str) or not raw_cookie_token:
            return None
        token_hash = hash_session_token(raw_cookie_token)
        sessions = self._uow.repo(AuthSessionRepository)
        async with self._uow.transaction():
            record = await sessions.get_with_user(token_hash)
            if record is None:
                return None
            session_row, user = record
            now = self._clock()
            absolute_deadline = session_row.created_at + _MAX
            idle_deadline = session_row.last_seen_at + _IDLE
            if now >= session_row.expires_at or now >= absolute_deadline or now >= idle_deadline:
                return None
            if now - session_row.last_seen_at >= _TOUCH:
                await sessions.touch(
                    session_row,
                    now=now,
                    expires_at=min(now + _IDLE, absolute_deadline),
                )
            return ResolvedSession(
                token_hash=token_hash,
                csrf_token=session_row.csrf_token,
                user=_user_view(user),
                created_at=session_row.created_at,
                last_seen_at=session_row.last_seen_at,
                expires_at=session_row.expires_at,
            )

    async def logout(self, raw_cookie_token: str | None) -> bool:
        """Delete the session named by the raw cookie token; idempotent."""

        if not isinstance(raw_cookie_token, str) or not raw_cookie_token:
            return False
        token_hash = hash_session_token(raw_cookie_token)
        async with self._uow.transaction():
            return await self._uow.repo(AuthSessionRepository).delete_by_hash(token_hash)


__all__ = ["AuthService", "AuthUserView", "LoginResult", "ResolvedSession"]
