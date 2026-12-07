"""Voiceprint: one 192-dimensional speaker embedding for a person."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import REAL, CheckConstraint, ForeignKey, Index, Text, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode
    from app.models.person import Person


@register_model("voiceprint")
class Voiceprint(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "voiceprint"
    __table_args__ = (
        CheckConstraint("quality >= 0 AND quality <= 1", name="ck_voiceprint_quality"),
        Index("ix_voiceprint_person_id_model", "person_id", "model"),
        Index("ix_voiceprint_episode_id", "episode_id"),
        Index(
            "voiceprint_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    person_id: Mapped[UUID] = mapped_column(
        ForeignKey("person.id", ondelete="CASCADE"), nullable=False
    )
    model: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(192), nullable=False)
    quality: Mapped[float] = mapped_column(
        REAL, nullable=False, server_default=text("0")
    )
    episode_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("episode.id", ondelete="SET NULL"), nullable=True
    )

    person: Mapped[Person] = relationship(
        back_populates="voiceprints", lazy="raise_on_sql"
    )
    episode: Mapped[Episode | None] = relationship(
        back_populates="voiceprints", lazy="raise_on_sql"
    )
