"""Episode: one master recording belonging to a show."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import CheckConstraint, Double, ForeignKey, Index, Integer, Text, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.face_track import FaceTrack
    from app.models.faceprint import Faceprint
    from app.models.job import Job
    from app.models.label import Label
    from app.models.person_match import PersonMatch
    from app.models.show import Show
    from app.models.source import Source
    from app.models.speaker_turn import SpeakerTurn
    from app.models.voiceprint import Voiceprint


@register_model("episode")
class Episode(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "episode"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending','ingesting','ready','failed')",
            name="ck_episode_status",
        ),
        CheckConstraint(
            "storage IN ('managed','reference')",
            name="ck_episode_storage",
        ),
        Index("ix_episode_show_id", "show_id"),
        Index(
            "uq_episode_show_source_hash",
            "show_id",
            "source_hash",
            unique=True,
            postgresql_where=text("source_hash IS NOT NULL"),
        ),
    )

    show_id: Mapped[UUID] = mapped_column(
        ForeignKey("show.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    source_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'pending'")
    )
    # ``managed`` copies media under datasets_dir; ``reference`` reads it from a
    # configured read-only media root and keeps only the workspace locally.
    storage: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'managed'")
    )
    # POSIX path, relative to datasets_dir, for the writable episode directory.
    workspace: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    # External bundle location for reference episodes (root name + relative path).
    media_root: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    media_path: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    # Transcript/SRT generation pointer for the object-store backend (Phase 2):
    # generation 0 with empty digests means "nothing published yet". Local mode
    # keeps the fixed analysis/transcript.json + analysis/captions.srt files and
    # never writes these columns.
    transcript_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    transcript_sha256: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    captions_sha256: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )

    show: Mapped[Show] = relationship(back_populates="episodes", lazy="raise_on_sql")
    sources: Mapped[list[Source]] = relationship(
        back_populates="episode",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    face_tracks: Mapped[list[FaceTrack]] = relationship(
        back_populates="episode",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    speaker_turns: Mapped[list[SpeakerTurn]] = relationship(
        back_populates="episode",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    person_matches: Mapped[list[PersonMatch]] = relationship(
        back_populates="episode",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    labels: Mapped[list[Label]] = relationship(
        back_populates="episode",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    jobs: Mapped[list[Job]] = relationship(
        back_populates="episode",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    voiceprints: Mapped[list[Voiceprint]] = relationship(
        back_populates="episode",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    faceprints: Mapped[list[Faceprint]] = relationship(
        back_populates="episode",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
