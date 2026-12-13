"""EpisodeSpeakerAudit: expected vs detected speech per roster person.

One row per (episode, person), recomputed by
TrackService.audit_episode_speakers after diarization (and on demand
for episodes diarized before the audit existed). expected_speech_s
is the union of the person's confirmed mic-cluster VAD intervals (mic
truth); for mic'd episodes that is bleed-inflated -- every lav hears the
room -- so the number is an upper bound, not solo speech.
detected_speech_s is the union of materialised turn time in clusters
confirmed-matched to the person. detected is true at or above
AUDIT_MIN_DETECTED_SPEECH_S (10 s); below that the speaker counts as
low-activity or lost for review purposes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Double,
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
    from app.models.person import Person


@register_model("episode_speaker_audit")
class EpisodeSpeakerAudit(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "episode_speaker_audit"
    __table_args__ = (
        UniqueConstraint(
            "episode_id",
            "person_id",
            name="uq_episode_speaker_audit_episode_id_person_id",
        ),
        CheckConstraint(
            "expected_speech_s >= 0", name="ck_episode_speaker_audit_expected_nonneg"
        ),
        CheckConstraint(
            "detected_speech_s >= 0", name="ck_episode_speaker_audit_detected_nonneg"
        ),
        CheckConstraint(
            "reason IN ('ok','lost','low_activity','no_speech')",
            name="ck_episode_speaker_audit_reason",
        ),
        Index("ix_episode_speaker_audit_episode_id", "episode_id"),
        Index("ix_episode_speaker_audit_person_id", "person_id"),
    )

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    person_id: Mapped[UUID] = mapped_column(
        ForeignKey("person.id", ondelete="CASCADE"), nullable=False
    )
    expected_speech_s: Mapped[float] = mapped_column(Double, nullable=False)
    detected_speech_s: Mapped[float] = mapped_column(Double, nullable=False)
    detected: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False)

    episode: Mapped[Episode] = relationship(lazy="raise_on_sql")
    person: Mapped[Person] = relationship(lazy="raise_on_sql")
