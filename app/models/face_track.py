"""FaceTrack: a clustered face in an episode's camera source."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    REAL,
    Boolean,
    CheckConstraint,
    Double,
    ForeignKey,
    Index,
    Integer,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.face_identity_match import FaceIdentityMatch
    from app.models.person_match import PersonMatch
    from app.models.source import Source


@register_model("face_track")
class FaceTrack(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "face_track"
    __table_args__ = (
        CheckConstraint("end_s >= start_s", name="ck_face_track_interval"),
        CheckConstraint("quality >= 0 AND quality <= 1", name="ck_face_track_quality"),
        Index("ix_face_track_episode_id_start_s", "episode_id", "start_s"),
        Index("ix_face_track_source_id", "source_id"),
        Index(
            "face_track_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    source_id: Mapped[UUID] = mapped_column(
        ForeignKey("source.id", ondelete="CASCADE"), nullable=False
    )
    start_s: Mapped[float] = mapped_column(Double, nullable=False)
    end_s: Mapped[float] = mapped_column(Double, nullable=False)
    cx: Mapped[float] = mapped_column(REAL, nullable=False)
    cy: Mapped[float] = mapped_column(REAL, nullable=False)
    w: Mapped[float] = mapped_column(REAL, nullable=False)
    h: Mapped[float] = mapped_column(REAL, nullable=False)
    cluster: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    quality: Mapped[float] = mapped_column(
        REAL, nullable=False, server_default=text("0")
    )
    embedding: Mapped[list[float] | None] = mapped_column(Vector(512), nullable=True)
    # Provenance of ``embedding``: the producing backend name and its raw
    # (pre-padding) output width. Both NULL on legacy rows embedded before
    # provenance was recorded; see IdentityService for the legacy rule.
    embedding_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Five normalised [x, y] points from the track's best detection; NULL when
    # the detector returned no usable landmarks.
    landmarks: Mapped[list[list[float]] | None] = mapped_column(JSONB, nullable=True)
    # Every accepted cluster member in timestamp order, as
    # ``{ts, cx, cy, w, h, score, landmarks}`` in normalised coordinates;
    # NULL on legacy rows detected before this column existed.
    detections: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JSONB, nullable=True
    )
    # Operator grouping override for the cross-camera identity clustering:
    # tracks sharing a non-null label are must-linked (pre-merged chunklets);
    # tracks with different non-null labels are cannot-linked to each other.
    # NULL means "no operator opinion; cluster by embedding alone".
    operator_cluster: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Operator-excluded phantom/poster/false-detection tracks leave the
    # identity clustering and mapping entirely.
    excluded: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )

    episode: Mapped[Episode] = relationship(
        back_populates="face_tracks", lazy="raise_on_sql"
    )
    source: Mapped[Source] = relationship(
        back_populates="face_tracks", lazy="raise_on_sql"
    )
    person_matches: Mapped[list[PersonMatch]] = relationship(
        back_populates="face_track",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
    face_identity_match: Mapped[FaceIdentityMatch | None] = relationship(
        back_populates="face_track",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
