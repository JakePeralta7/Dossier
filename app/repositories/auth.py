"""Auth identity, session and API-token queries.

All methods are SQL-only; the auth services own transaction boundaries and the
unit of work commits. ``AuthSession`` and ``AuthToken`` rows are looked up by
the sha256 hex digest of the raw credential, never by the credential itself.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, cast
from uuid import UUID

from sqlalchemy import delete, func, or_, select

from app.core.auth import SESSION_IDLE_SECONDS, SESSION_MAX_SECONDS
from app.core.exceptions import NotFoundError
from app.models.auth import AuthSession, AuthToken, AuthUser
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(AuthUser)
class AuthUserRepository(BaseRepository[AuthUser]):
    model = AuthUser

    async def find_by_identity(self, oidc_issuer: str, oidc_subject: str) -> AuthUser | None:
        stmt = self._select().where(
            AuthUser.oidc_issuer == oidc_issuer,
            AuthUser.oidc_subject == oidc_subject,
        )
        return await self._session.scalar(stmt)

    async def require_by_identity(self, oidc_issuer: str, oidc_subject: str) -> AuthUser:
        user = await self.find_by_identity(oidc_issuer, oidc_subject)
        if user is None:
            raise NotFoundError(AuthUser.__name__, (oidc_issuer, oidc_subject))
        return user


@register_repository(AuthSession)
class AuthSessionRepository(BaseRepository[AuthSession]):
    model = AuthSession

    async def create(
        self,
        *,
        user_id: UUID,
        token_hash: str,
        csrf_token: str,
        created_at: datetime,
        expires_at: datetime,
    ) -> AuthSession:
        record = AuthSession(
            user_id=user_id,
            token_hash=token_hash,
            csrf_token=csrf_token,
            created_at=created_at,
            last_seen_at=created_at,
            expires_at=expires_at,
        )
        return await self.add(record)

    async def get_with_user(self, token_hash: str) -> tuple[AuthSession, AuthUser] | None:
        stmt = (
            select(AuthSession, AuthUser)
            .join(AuthUser, AuthUser.id == AuthSession.user_id)
            .where(AuthSession.token_hash == token_hash)
        )
        row = (await self._session.execute(stmt)).first()
        if row is None:
            return None
        session_row, user = row
        return session_row, user

    async def touch(self, record: AuthSession, *, now: datetime, expires_at: datetime) -> None:
        record.last_seen_at = now
        record.expires_at = expires_at
        await self._session.flush()

    async def delete_by_hash(self, token_hash: str) -> bool:
        record = await self.get(token_hash)
        if record is None:
            return False
        await self.delete(record)
        return True

    async def delete_expired(self, *, now: datetime) -> int:
        """Drop sessions past their idle or absolute lifetime; returns count."""

        idle_cutoff = now - timedelta(seconds=SESSION_IDLE_SECONDS)
        max_cutoff = now - timedelta(seconds=SESSION_MAX_SECONDS)
        stmt = delete(AuthSession).where(
            or_(
                AuthSession.expires_at <= now,
                AuthSession.last_seen_at <= idle_cutoff,
                AuthSession.created_at <= max_cutoff,
            )
        )
        result = await self._session.execute(stmt)
        return int(cast(Any, result).rowcount or 0)


@register_repository(AuthToken)
class AuthTokenRepository(BaseRepository[AuthToken]):
    model = AuthToken

    async def get_with_user(self, token_hash: str) -> tuple[AuthToken, AuthUser] | None:
        stmt = (
            select(AuthToken, AuthUser)
            .join(AuthUser, AuthUser.id == AuthToken.user_id)
            .where(AuthToken.token_hash == token_hash)
        )
        row = (await self._session.execute(stmt)).first()
        if row is None:
            return None
        token_row, user = row
        return token_row, user

    async def list_for_user(
        self, user_id: UUID, *, limit: int | None = None, offset: int = 0
    ) -> list[AuthToken]:
        stmt = (
            self._select()
            .where(AuthToken.user_id == user_id)
            .order_by(AuthToken.created_at.desc(), AuthToken.id.desc())
        )
        if limit is not None:
            stmt = stmt.limit(limit).offset(offset)
        return list((await self._session.scalars(stmt)).all())

    async def count_for_user(self, user_id: UUID) -> int:
        stmt = select(func.count()).select_from(AuthToken).where(AuthToken.user_id == user_id)
        return int((await self._session.scalar(stmt)) or 0)

    async def find_for_user(self, user_id: UUID, token_id: UUID) -> AuthToken | None:
        stmt = self._select().where(AuthToken.user_id == user_id, AuthToken.id == token_id)
        return (await self._session.scalars(stmt)).first()

    async def touch_last_used(self, record: AuthToken, *, now: datetime) -> None:
        record.last_used_at = now
        await self._session.flush()

    async def revoke(self, record: AuthToken, *, now: datetime) -> None:
        record.revoked_at = now
        await self._session.flush()


__all__ = ["AuthSessionRepository", "AuthTokenRepository", "AuthUserRepository"]
