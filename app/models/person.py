"""Person: a roster member of a show, their seats and microphones."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import ForeignKey, Index, Text, UniqueConstraint, cast, text
from sqlalchemy.dialects.postgresql import ARRAY, CITEXT, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.face_identity_match import FaceIdentityMatch
    from app.models.faceprint import Faceprint
    from app.models.mic import Mic
    from app.models.person_match import PersonMatch
    from app.models.seat import Seat
    from app.models.show import Show
    from app.models.voiceprint import Voiceprint


@register_model("person")
class Person(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "person"
    __table_args__ = (
        UniqueConstraint("show_id", "name"),
        Index("ix_person_show_id", "show_id"),
        Index(
            "ix_person_name_trgm",
            cast(text("name"), Text).label("name"),
            postgresql_using="gin",
            postgresql_ops={"name": "gin_trgm_ops"},
        ),
        Index("ix_person_aliases", "aliases", postgresql_using="gin"),
    )

    show_id: Mapped[UUID] = mapped_column(
        ForeignKey("show.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(CITEXT, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    aliases: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'::text[]")
    )
    consent: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )

    show: Mapped[Show] = relationship(back_populates="people", lazy="raise_on_sql")
    voiceprints: Mapped[list[Voiceprint]] = relationship(
        back_populates="person",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    faceprints: Mapped[list[Faceprint]] = relationship(
        back_populates="person",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    seats: Mapped[list[Seat]] = relationship(
        back_populates="person",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    mics: Mapped[list[Mic]] = relationship(
        back_populates="person",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    person_matches: Mapped[list[PersonMatch]] = relationship(
        back_populates="person",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    face_identity_matches: Mapped[list[FaceIdentityMatch]] = relationship(
        back_populates="person",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
