"""PersonMatch: the mapping between a diarization cluster and a person."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    REAL,
    Boolean,
    ForeignKey,
    Index,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.face_track import FaceTrack
    from app.models.person import Person


@register_model("person_match")
class PersonMatch(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "person_match"
    __table_args__ = (
        UniqueConstraint("episode_id", "cluster"),
        Index("ix_person_match_person_id", "person_id"),
        Index("ix_person_match_face_track_id", "face_track_id"),
        Index(
            "ix_person_match_confirmed",
            "episode_id",
            postgresql_where=text("confirmed"),
        ),
    )

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    cluster: Mapped[str] = mapped_column(Text, nullable=False)
    person_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("person.id", ondelete="SET NULL"), nullable=True
    )
    face_track_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("face_track.id", ondelete="SET NULL"), nullable=True
    )
    score: Mapped[float] = mapped_column(
        REAL, nullable=False, server_default=text("0")
    )
    margin: Mapped[float] = mapped_column(
        REAL, nullable=False, server_default=text("0")
    )
    method: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    confirmed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )

    episode: Mapped[Episode] = relationship(
        back_populates="person_matches", lazy="raise_on_sql"
    )
    person: Mapped[Person | None] = relationship(
        back_populates="person_matches", lazy="raise_on_sql"
    )
    face_track: Mapped[FaceTrack | None] = relationship(
        back_populates="person_matches", lazy="raise_on_sql"
    )
