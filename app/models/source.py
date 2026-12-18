"""Source: one media file (angle, microphone or mixed) of an episode."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    Double,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.enums import SourceKind
from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import SourceKindText
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.face_track import FaceTrack

# The DB stays text + CHECK; the constraint text is derived from the enum so a
# new SourceKind member cannot drift from the constraint silently.
_SOURCE_KIND_CHECK = "kind IN (" + ",".join(f"'{kind.value}'" for kind in SourceKind) + ")"


@register_model("source")
class Source(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "source"
    __table_args__ = (
        CheckConstraint(_SOURCE_KIND_CHECK, name="ck_source_kind"),
        CheckConstraint(
            "stream_index IS NULL OR stream_index >= 0",
            name="ck_source_stream_index",
        ),
        UniqueConstraint("episode_id", "kind", "key"),
        Index(
            "uq_source_episode_kind_sha256",
            "episode_id",
            "kind",
            "sha256",
            unique=True,
            postgresql_where=text("sha256 <> ''"),
        ),
    )

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[SourceKind] = mapped_column(SourceKindText, nullable=False)
    key: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    path: Mapped[str] = mapped_column(Text, nullable=False)
    # Named audio stream inside a multi-track container. ``None`` means the
    # source is a whole file (an angle, a separate microphone file or a mix).
    stream_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # ``program`` for the editorial angle, otherwise the bundle role.
    role: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    sha256: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fps: Mapped[float | None] = mapped_column(Double, nullable=True)
    sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    channels: Mapped[int | None] = mapped_column(Integer, nullable=True)

    episode: Mapped[Episode] = relationship(back_populates="sources", lazy="raise_on_sql")
    face_tracks: Mapped[list[FaceTrack]] = relationship(
        back_populates="source",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise_on_sql",
    )
