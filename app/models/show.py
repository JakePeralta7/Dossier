"""Show: a roster and the episodes that belong to it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import Index, Text, UniqueConstraint, cast, text
from sqlalchemy.dialects.postgresql import CITEXT
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.person import Person
    from app.models.season import Season


@register_model("show")
class Show(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "show"
    __table_args__ = (
        UniqueConstraint("name"),
        Index(
            "ix_show_name_trgm",
            cast(text("name"), Text).label("name"),
            postgresql_using="gin",
            postgresql_ops={"name": "gin_trgm_ops"},
        ),
    )

    name: Mapped[str] = mapped_column(CITEXT, nullable=False)
    language: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'he'")
    )

    episodes: Mapped[list[Episode]] = relationship(
        back_populates="show",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    people: Mapped[list[Person]] = relationship(
        back_populates="show",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    seasons: Mapped[list[Season]] = relationship(
        back_populates="show",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
