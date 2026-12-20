"""API-token request/response models.

Metadata only on every read: the plaintext ``token`` appears in
:class:`ApiTokenCreatedOut` exactly once, and neither the hash nor any
credential material is ever serialized.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field, field_validator

from app.api.schemas.common import APIModel, Page
from app.services.auth_tokens import NAME_MAX_LENGTH


class ApiTokenCreate(APIModel):
    """Requested token: name, optional read/write scopes, optional expiry."""

    name: str = Field(min_length=1, max_length=NAME_MAX_LENGTH)
    scopes: list[Literal["read", "write"]] | None = None
    expires_at: datetime | None = None

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must not be blank")
        return cleaned

    @field_validator("expires_at")
    @classmethod
    def _require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("expires_at must include a timezone offset")
        return value


class ApiTokenOut(APIModel):
    """Token metadata safe to return (never the hash or plaintext)."""

    id: UUID
    name: str
    scopes: list[str]
    created_at: datetime
    updated_at: datetime
    last_used_at: datetime | None = None
    expires_at: datetime
    revoked_at: datetime | None = None
    age_days: int = 0
    days_until_expiry: int | None = None
    rotation_due: bool = False
    rotation_reasons: list[str] = Field(default_factory=list)


class ApiTokenCreatedOut(ApiTokenOut):
    """Creation response: the plaintext ``token`` is shown here once only."""

    token: str


class ApiTokenListOut(Page[ApiTokenOut]):
    """One page of the caller's tokens, newest first (ADR 0014 envelope)."""


__all__ = ["ApiTokenCreate", "ApiTokenCreatedOut", "ApiTokenListOut", "ApiTokenOut"]
