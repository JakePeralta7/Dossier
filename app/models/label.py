"""Label: a human annotation anchored to an episode timeline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import CheckConstraint, Double, ForeignKey, Index, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode


@register_model("label")
class Label(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "label"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('turn','face','person','shot')", name="ck_label_kind"
        ),
        Index("ix_label_episode_id_kind", "episode_id", "kind"),
        Index(
            "ix_label_value",
            "value",
            postgresql_using="gin",
            postgresql_ops={"value": "jsonb_path_ops"},
        ),
    )

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    start_s: Mapped[Double | None] = mapped_column(Double, nullable=True)
    end_s: Mapped[Double | None] = mapped_column(Double, nullable=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    author: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )

    episode: Mapped[Episode] = relationship(
        back_populates="labels", lazy="raise_on_sql"
    )
