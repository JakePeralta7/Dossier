"""TurnSpeakerEvidence: one scored attempt at naming a turn's speaker.

The evidence trail behind the materialised attribution on
``speaker_turn`` (``resolved_person_id`` / ``resolution_confidence`` /
``resolution_kind``). A resolution run writes one row per attempted kind
that produced a candidate, in precedence order, plus a deciding row: the
winning kind's row carries the person, and an unattributed turn's
deciding row is kind ``unattributed`` with ``person_id`` NULL and every
attempt summarised in ``detail`` so "why unattributed" stays answerable.
Manual operator rows (kind ``manual``) are operator-owned: re-resolution
regenerates every auto row and never touches them, and a partial unique
index keeps at most one manual row per turn.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.person import Person
    from app.models.speaker_turn import SpeakerTurn

EVIDENCE_KIND_SQL = (
    "'mic','voiceprint','face_voice','asd','manual','unattributed'"
)


@register_model("turn_speaker_evidence")
class TurnSpeakerEvidence(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "turn_speaker_evidence"
    __table_args__ = (
        CheckConstraint(
            f"kind IN ({EVIDENCE_KIND_SQL})", name="ck_turn_speaker_evidence_kind"
        ),
        Index("ix_turn_speaker_evidence_turn_id", "turn_id"),
        Index("ix_turn_speaker_evidence_episode_id", "episode_id"),
        Index("ix_turn_speaker_evidence_person_id", "person_id"),
        Index(
            "uq_turn_speaker_evidence_manual_per_turn",
            "turn_id",
            unique=True,
            postgresql_where=text("kind = 'manual'"),
        ),
    )

    turn_id: Mapped[UUID] = mapped_column(
        ForeignKey("speaker_turn.id", ondelete="CASCADE"), nullable=False
    )
    # Denormalised from the turn for episode-wide queries (evidence by
    # episode, listing unattributed turns); turns never change episode.
    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    person_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("person.id", ondelete="SET NULL"), nullable=True
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[float | None] = mapped_column(Double, nullable=True)
    detail: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    fingerprint: Mapped[str | None] = mapped_column(Text, nullable=True)
    run_id: Mapped[UUID | None] = mapped_column(nullable=True)
    resolved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text("now()")
    )

    turn: Mapped[SpeakerTurn] = relationship(
        back_populates="speaker_evidence", lazy="raise_on_sql"
    )
    episode: Mapped[Episode] = relationship(lazy="raise_on_sql")
    person: Mapped[Person | None] = relationship(lazy="raise_on_sql")