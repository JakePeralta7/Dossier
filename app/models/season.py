"""Season: a named grouping of episodes within a show."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import ForeignKey, Index, UniqueConstraint
from sqlalchemy.dialects.postgresql import CITEXT
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.show import Show


@register_model("season")
class Season(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "season"
    __table_args__ = (
        UniqueConstraint("show_id", "name"),
        Index("ix_season_show_id", "show_id"),
    )

    show_id: Mapped[UUID] = mapped_column(
        ForeignKey("show.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(CITEXT, nullable=False)

    show: Mapped[Show] = relationship(back_populates="seasons", lazy="raise_on_sql")
    # Episodes become unseasoned when the season goes away (FK SET NULL), so
    # no cascade: the database, not the ORM, detaches them on delete.
    episodes: Mapped[list[Episode]] = relationship(
        back_populates="season",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
