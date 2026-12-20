"""Auth identities, sessions and API tokens.

``auth_users`` holds the immutable provider identity ``(oidc_issuer,
oidc_subject)`` plus the display profile refreshed from merged OIDC claims on
every login. ``auth_sessions`` is keyed by the sha256 hex digest of the raw
cookie token (the raw token is never persisted), carries the session-bound CSRF
token and expires under the fleet idle/absolute session rules.
``auth_tokens`` holds programmatic ``dos_`` API tokens: only the SHA-256 hex
digest, the read/write scopes, a required expiry and an immediate revocation
timestamp - the plaintext is shown once at creation and never stored.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model


@register_model("auth_users")
class AuthUser(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "auth_users"
    __table_args__ = (UniqueConstraint("oidc_issuer", "oidc_subject"),)

    oidc_issuer: Mapped[str] = mapped_column(Text, nullable=False)
    oidc_subject: Mapped[str] = mapped_column(Text, nullable=False)
    email: Mapped[str | None] = mapped_column(Text, nullable=True)
    name: Mapped[str | None] = mapped_column(Text, nullable=True)
    preferred_username: Mapped[str | None] = mapped_column(Text, nullable=True)


@register_model("auth_sessions")
class AuthSession(CreatedAtMixin, Base):
    __tablename__ = "auth_sessions"
    __table_args__ = (
        Index("ix_auth_sessions_user_id", "user_id"),
        Index("ix_auth_sessions_expires_at", "expires_at"),
    )

    # sha256(raw cookie token) hex digest; the raw token is never stored.
    token_hash: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("auth_users.id", ondelete="CASCADE"), nullable=False
    )
    csrf_token: Mapped[str] = mapped_column(Text, nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


@register_model("auth_tokens")
class AuthToken(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    """One hashed, scoped, revocable, expiring API token owned by a user."""

    __tablename__ = "auth_tokens"
    __table_args__ = (
        Index("ix_auth_tokens_user_id", "user_id"),
        Index("ix_auth_tokens_expires_at", "expires_at"),
        CheckConstraint(
            "char_length(token_hash) = 64",
            name="ck_auth_tokens_token_hash_length",
        ),
        CheckConstraint(
            "cardinality(scopes) >= 1 AND scopes <@ ARRAY['read', 'write']::text[]",
            name="ck_auth_tokens_scopes",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("auth_users.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    # sha256(raw token) hex digest; the raw token is never stored.
    token_hash: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    scopes: Mapped[list[str]] = mapped_column(
        ARRAY(Text),
        nullable=False,
        server_default=text("ARRAY['read']::text[]"),
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Required: there is no never-expiring token option for new apps.
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


__all__ = ["AuthSession", "AuthToken", "AuthUser"]
