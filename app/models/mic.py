"""Mic: a person's microphone track title and gain in the master."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import REAL, ForeignKey, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.person import Person


@register_model("mic")
class Mic(CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "mic"

    person_id: Mapped[UUID] = mapped_column(
        ForeignKey("person.id", ondelete="CASCADE"), primary_key=True
    )
    track_title: Mapped[str] = mapped_column(Text, primary_key=True)
    gain_db: Mapped[float | None] = mapped_column(REAL, nullable=True)

    person: Mapped[Person] = relationship(back_populates="mics", lazy="raise_on_sql")
