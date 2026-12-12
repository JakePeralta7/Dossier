"""FaceIdentityMatch: the mapping between one face track and a person.

Face identity attaches to a person separately from voice: a face track (and,
by batch, every track of the face cluster it belongs to) may name a person
independently of any ``person_match`` voice row. Grouping tracks into
identity clusters is an operator/algorithm act; this table only records the
resulting per-track person assignment and its confirmation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import Boolean, ForeignKey, Index, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.face_track import FaceTrack
    from app.models.person import Person


@register_model("face_identity_match")
class FaceIdentityMatch(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "face_identity_match"
    __table_args__ = (
        UniqueConstraint("episode_id", "face_track_id"),
        Index("ix_face_identity_match_episode_id", "episode_id"),
        Index("ix_face_identity_match_person_id", "person_id"),
        Index("ix_face_identity_match_face_track_id", "face_track_id"),
    )

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    face_track_id: Mapped[UUID] = mapped_column(
        ForeignKey("face_track.id", ondelete="CASCADE"), nullable=False
    )
    person_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("person.id", ondelete="CASCADE"), nullable=True
    )
    confirmed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )

    episode: Mapped[Episode] = relationship(
        back_populates="face_identity_matches", lazy="raise_on_sql"
    )
    face_track: Mapped[FaceTrack] = relationship(
        back_populates="face_identity_match", lazy="raise_on_sql"
    )
    person: Mapped[Person | None] = relationship(
        back_populates="face_identity_matches", lazy="raise_on_sql"
    )
