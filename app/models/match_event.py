"""MatchEvent: an audit trail for identity writes on an episode's clusters.

Every stamp, unconfirm, merge and split appends one row inside the same
transaction as the write it describes. ``cluster`` is the cluster that survives
or is created by the action; ``from_cluster`` names the cluster it came from
(the merge source, the split source). ``payload`` carries the before/after
match snapshots and the moved turn ids only: never embeddings, voiceprints or
face images.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import CheckConstraint, ForeignKey, Index, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model


@register_model("match_event")
class MatchEvent(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "match_event"
    __table_args__ = (
        CheckConstraint(
            "action IN ('assign','confirm','unconfirm','merge','split',"
            "'face_assign','face_confirm','face_merge','face_split',"
            "'face_exclude','face_include')",
            name="ck_match_event_action",
        ),
        Index("ix_match_event_episode_id_created_at", "episode_id", "created_at"),
    )

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    cluster: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    person_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("person.id", ondelete="SET NULL"), nullable=True
    )
    face_track_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("face_track.id", ondelete="SET NULL"), nullable=True
    )
    from_cluster: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
