"""API-token use cases: create, list, revoke and Bearer resolution.

Framework-free like the rest of the service layer: no FastAPI/HTTP types, no
raw token in logs. The plaintext leaves this module exactly once (the create
result); persistence holds only the SHA-256 digest. Resolution is the
authorization boundary: expired and revoked tokens resolve to None,
``last_used_at`` is throttled to one write per minute, and a failed touch can
never fail the request.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from app.core.auth_tokens import (
    LAST_USED_THROTTLE,
    generate_api_token,
    hash_api_token,
    normalize_scopes,
    resolve_expiry,
    rotation_reminder,
    utcnow,
)
from app.core.exceptions import InvalidOperationError
from app.models.auth import AuthToken
from app.repositories.auth import AuthTokenRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.auth import AuthUserView
from app.services.base import BaseService

logger = logging.getLogger("dossier.auth")

NAME_MAX_LENGTH = 100
#: Server-enforced bounds for the metadata list (ADR 0014 Page envelope).
LIST_DEFAULT_LIMIT = 50
LIST_MAX_LIMIT = 200


@dataclass(frozen=True, slots=True)
class ApiTokenView:
    """Token metadata safe to return on every read (never the hash/plaintext)."""

    id: UUID
    name: str
    scopes: tuple[str, ...]
    created_at: datetime
    updated_at: datetime
    last_used_at: datetime | None
    expires_at: datetime
    revoked_at: datetime | None
    age_days: int
    days_until_expiry: int | None
    rotation_due: bool
    rotation_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CreatedApiToken:
    """Creation result; ``token`` is the one-time plaintext reveal."""

    token: str
    view: ApiTokenView


@dataclass(frozen=True, slots=True)
class ApiTokenPage:
    """One offset-paginated page of token metadata (ADR 0014 envelope)."""

    items: tuple[ApiTokenView, ...]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True, slots=True)
class ResolvedApiToken:
    """A live Bearer token plus its owner and scopes."""

    token_id: UUID
    scopes: tuple[str, ...]
    user: AuthUserView
    last_used_at: datetime | None
    expires_at: datetime


def _view(record: AuthToken, *, now: datetime) -> ApiTokenView:
    reminder = rotation_reminder(record.created_at, record.expires_at, now=now)
    return ApiTokenView(
        id=record.id,
        name=record.name,
        scopes=tuple(record.scopes),
        created_at=record.created_at,
        updated_at=record.updated_at,
        last_used_at=record.last_used_at,
        expires_at=record.expires_at,
        revoked_at=record.revoked_at,
        age_days=reminder.age_days,
        days_until_expiry=reminder.days_until_expiry,
        rotation_due=reminder.rotation_due,
        rotation_reasons=reminder.reasons,
    )


class AuthTokenService(BaseService):
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__(uow)
        self._clock = clock or utcnow

    async def create(
        self,
        *,
        user_id: UUID,
        name: str,
        scopes: Iterable[str] | None,
        expires_at: datetime | None,
    ) -> CreatedApiToken:
        """Mint one token for *user_id*; the plaintext is returned only here."""

        cleaned = name.strip() if isinstance(name, str) else ""
        if not cleaned:
            raise InvalidOperationError("token name must not be empty")
        if len(cleaned) > NAME_MAX_LENGTH:
            raise InvalidOperationError(f"token name must be at most {NAME_MAX_LENGTH} characters")
        try:
            normalized = normalize_scopes(scopes)
        except ValueError as exc:
            raise InvalidOperationError(str(exc)) from None
        now = self._clock()
        try:
            expiry = resolve_expiry(expires_at, now=now)
        except ValueError as exc:
            raise InvalidOperationError(str(exc)) from None

        plaintext = generate_api_token()
        async with self._uow.transaction():
            record = await self._uow.repo(AuthTokenRepository).add(
                AuthToken(
                    user_id=user_id,
                    name=cleaned,
                    token_hash=hash_api_token(plaintext),
                    scopes=normalized,
                    expires_at=expiry,
                )
            )
        logger.info(
            "API token created id=%s name=%s user_id=%s scopes=%s",
            record.id,
            record.name,
            record.user_id,
            ",".join(record.scopes),
        )
        return CreatedApiToken(token=plaintext, view=_view(record, now=now))

    async def list_for_user(
        self, user_id: UUID, *, limit: int = LIST_DEFAULT_LIMIT, offset: int = 0
    ) -> ApiTokenPage:
        """One page of *user_id*'s tokens, newest first (metadata only)."""

        now = self._clock()
        async with self._uow.transaction():
            repo = self._uow.repo(AuthTokenRepository)
            total = await repo.count_for_user(user_id)
            records = await repo.list_for_user(user_id, limit=limit, offset=offset)
        return ApiTokenPage(
            items=tuple(_view(record, now=now) for record in records),
            total=total,
            limit=limit,
            offset=offset,
        )

    async def revoke(self, *, user_id: UUID, token_id: UUID) -> bool:
        """Revoke one of the caller's tokens; False when it is not theirs."""

        now = self._clock()
        async with self._uow.transaction():
            repo = self._uow.repo(AuthTokenRepository)
            record = await repo.find_for_user(user_id, token_id)
            if record is None:
                return False
            if record.revoked_at is None:
                await repo.revoke(record, now=now)
        logger.info("API token revoked id=%s user_id=%s", token_id, user_id)
        return True

    async def resolve(self, raw_token: str | None) -> ResolvedApiToken | None:
        """Resolve a raw Bearer credential to its live token and owner.

        Unknown, expired and revoked tokens are indistinguishable (None).
        A due ``last_used_at`` touch runs in its own transaction and any
        failure is logged by type only - never raised into the request.
        """

        if not isinstance(raw_token, str) or not raw_token:
            return None
        token_hash = hash_api_token(raw_token)
        now = self._clock()
        async with self._uow.transaction():
            found = await self._uow.repo(AuthTokenRepository).get_with_user(token_hash)
            if found is None:
                return None
            record, user = found
            if record.revoked_at is not None or now >= record.expires_at:
                return None
            should_touch = (
                record.last_used_at is None or now - record.last_used_at >= LAST_USED_THROTTLE
            )
            # Snapshot before the touch: a failed touch rolls the session back
            # (possibly expiring ORM state) and must not affect the result.
            resolved = ResolvedApiToken(
                token_id=record.id,
                scopes=tuple(record.scopes),
                user=AuthUserView(
                    id=user.id,
                    email=user.email,
                    name=user.name,
                    preferred_username=user.preferred_username,
                ),
                last_used_at=record.last_used_at,
                expires_at=record.expires_at,
            )
        if should_touch:
            try:
                async with self._uow.transaction():
                    await self._uow.repo(AuthTokenRepository).touch_last_used(record, now=now)
            except Exception as exc:  # noqa: BLE001 - bookkeeping never fails the request
                logger.warning("API token last_used update failed (%s)", type(exc).__name__)
        return resolved


__all__ = [
    "ApiTokenPage",
    "ApiTokenView",
    "AuthTokenService",
    "CreatedApiToken",
    "LIST_DEFAULT_LIMIT",
    "LIST_MAX_LIMIT",
    "NAME_MAX_LENGTH",
    "ResolvedApiToken",
]
