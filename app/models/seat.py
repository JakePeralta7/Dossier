"""Seat: a person's fixed position in a camera frame."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import REAL, CheckConstraint, ForeignKey, Text, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.person import Person


@register_model("seat")
class Seat(CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "seat"
    __table_args__ = (
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_seat_confidence"),
        CheckConstraint("origin IN ('derived','manual')", name="ck_seat_origin"),
    )

    person_id: Mapped[UUID] = mapped_column(
        ForeignKey("person.id", ondelete="CASCADE"), primary_key=True
    )
    camera_key: Mapped[str] = mapped_column(Text, primary_key=True)
    cx: Mapped[float] = mapped_column(REAL, nullable=False)
    cy: Mapped[float] = mapped_column(REAL, nullable=False)
    confidence: Mapped[float] = mapped_column(
        REAL, nullable=False, server_default=text("0")
    )
    # Who wrote this row: cluster derivation ('derived') or an operator
    # adjustment ('manual'). Derivation never deletes or overwrites a
    # manual seat; confidence cannot carry this (it is exported as a
    # confidence value), hence the explicit column (migration 0020).
    origin: Mapped[str] = mapped_column(
        Text, nullable=False, default="manual", server_default=text("'manual'")
    )

    person: Mapped[Person] = relationship(back_populates="seats", lazy="raise_on_sql")
