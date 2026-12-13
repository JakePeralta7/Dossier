"""SpeakerTurn: a diarized speaker interval in an episode."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    REAL,
    Boolean,
    CheckConstraint,
    Double,
    ForeignKey,
    Index,
    Text,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.person import Person
    from app.models.speaker_evidence import TurnSpeakerEvidence


@register_model("speaker_turn")
class SpeakerTurn(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "speaker_turn"
    __table_args__ = (
        CheckConstraint("end_s >= start_s", name="ck_speaker_turn_interval"),
        CheckConstraint("origin IN ('model','human')", name="ck_speaker_turn_origin"),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name="ck_speaker_turn_confidence"
        ),
        Index("ix_speaker_turn_episode_id_start_s", "episode_id", "start_s"),
        Index("ix_speaker_turn_episode_id_cluster", "episode_id", "cluster"),
        Index("ix_speaker_turn_face_track_id", "face_track_id"),
        Index("ix_speaker_turn_resolved_person_id", "resolved_person_id"),
        CheckConstraint(
            "resolution_kind IS NULL OR resolution_kind IN "
            "('mic','voiceprint','face_voice','asd','manual','unattributed')",
            name="ck_speaker_turn_resolution_kind",
        ),
    )

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    cluster: Mapped[str] = mapped_column(Text, nullable=False)
    start_s: Mapped[Double] = mapped_column(Double, nullable=False)
    end_s: Mapped[Double] = mapped_column(Double, nullable=False)
    origin: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'model'")
    )
    confidence: Mapped[Double] = mapped_column(
        REAL, nullable=False, server_default=text("0")
    )
    # True when another cluster spoke over this turn. Nullable because rows
    # written before overlap detection (and human edits) may not know.
    overlap: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # Maximum in-turn ASD frame score on the program angle; NULL when no
    # overlapping track or no in-turn frame produced a score.
    asd_score: Mapped[float | None] = mapped_column(REAL, nullable=True)
    # The program-angle face track that produced ``asd_score``; NULL when no
    # candidate. SET NULL because tracks are recreated on every face run.
    face_track_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("face_track.id", ondelete="SET NULL"), nullable=True
    )
    # Materialised person attribution from the latest resolution run (see
    # app.services.speaker_evidence). NULL person with kind
    # 'unattributed' means resolution ran and abstained; all NULL means
    # resolution has never run for this turn (e.g. pre-0022 turns).
    resolved_person_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("person.id", ondelete="SET NULL"), nullable=True
    )
    resolution_confidence: Mapped[float | None] = mapped_column(
        Double, nullable=True
    )
    resolution_kind: Mapped[str | None] = mapped_column(Text, nullable=True)

    episode: Mapped[Episode] = relationship(
        back_populates="speaker_turns", lazy="raise_on_sql"
    )
    resolved_person: Mapped[Person | None] = relationship(lazy="raise_on_sql")
    speaker_evidence: Mapped[list[TurnSpeakerEvidence]] = relationship(
        back_populates="turn", lazy="raise_on_sql", passive_deletes=True
    )
