"""ShowResource: a validated, content-addressed asset of one show.

Fonts, end cards, brand images and SFX are per-show catalog entries with no
bundled defaults. The blob lives under ``settings.resources_dir`` and the row
keeps its POSIX-relative path, hash and validated metadata.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import CITEXT, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.show import Show


@register_model("show_resource")
class ShowResource(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "show_resource"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('font','end_card','brand','sfx')",
            name="ck_show_resource_kind",
        ),
        # One active resource per (show, kind, name); archived revisions are
        # exempt so a replace keeps its history.
        Index(
            "uq_show_resource_active_name",
            "show_id",
            "kind",
            "name",
            unique=True,
            postgresql_where=text("archived_at IS NULL"),
        ),
        Index("ix_show_resource_show_id_kind", "show_id", "kind"),
        Index("ix_show_resource_sha256", "sha256"),
    )

    show_id: Mapped[UUID] = mapped_column(
        ForeignKey("show.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(CITEXT, nullable=False)
    # The display name from the upload; never used to build a path.
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    mime: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)
    # POSIX-relative under resources_dir: <show_id>/<kind>/<sha256>/<filename>.
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)
    # ``metadata`` is reserved on declarative classes, so the attribute is
    # ``details`` while the column (and the future API field) is ``metadata``.
    details: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    archived_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    show: Mapped[Show] = relationship(lazy="raise_on_sql")
