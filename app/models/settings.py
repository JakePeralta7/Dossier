"""PostgreSQL-backed runtime settings, encrypted secrets and setup state.

``settings_values`` stores non-secret runtime settings as JSONB key/value
rows, ``settings_secrets`` stores only Fernet ciphertexts (never plaintext),
and ``settings_state`` is a singleton row carrying the global monotonic
revision, setup completion marker and one-time legacy import marker.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, CheckConstraint, DateTime, SmallInteger, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.registry import register_model


@register_model("settings_state")
class SettingsState(Base):
    __tablename__ = "settings_state"
    __table_args__ = (CheckConstraint("id = 1", name="ck_settings_state_singleton"),)

    id: Mapped[int] = mapped_column(
        SmallInteger, primary_key=True, default=1, server_default=text("1")
    )
    revision: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default=text("0")
    )
    setup_completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    legacy_imported_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    updated_by: Mapped[str | None] = mapped_column(Text, nullable=True)


@register_model("settings_values")
class SettingsValue(Base):
    __tablename__ = "settings_values"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[Any] = mapped_column(JSONB, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    updated_by: Mapped[str | None] = mapped_column(Text, nullable=True)


@register_model("settings_secrets")
class SettingsSecret(Base):
    __tablename__ = "settings_secrets"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    ciphertext: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    updated_by: Mapped[str | None] = mapped_column(Text, nullable=True)


__all__ = ["SettingsSecret", "SettingsState", "SettingsValue"]
