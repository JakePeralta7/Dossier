"""Job: durable state for every queued ingest, detection or training task."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    REAL,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model

if TYPE_CHECKING:
    from app.models.episode import Episode


@register_model("job")
class Job(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "job"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued','running','succeeded','failed','cancelled')",
            name="ck_job_status",
        ),
        CheckConstraint("progress >= 0 AND progress <= 1", name="ck_job_progress"),
        Index("ix_job_status_created_at", "status", "created_at"),
        Index("ix_job_episode_id", "episode_id"),
        Index(
            "uq_job_input",
            "episode_id",
            "kind",
            "input_hash",
            unique=True,
            postgresql_where=text("input_hash <> ''"),
            postgresql_nulls_not_distinct=True,
        ),
    )

    episode_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("episode.id", ondelete="SET NULL"), nullable=True
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'queued'")
    )
    progress: Mapped[float] = mapped_column(
        REAL, nullable=False, server_default=text("0")
    )
    message: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    input_hash: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    # The validated task keyword arguments. The input hash is derived from
    # them, and the reconciler re-enqueues from this column alone.
    params: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    log_path: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("''")
    )
    # When the arq job was last confirmed to be held by a queue. NULL means the
    # row was created but never enqueued (or was reset for a rerun); the
    # reconciler treats created_at as the anchor in that case.
    enqueued_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    episode: Mapped[Episode | None] = relationship(
        back_populates="jobs", lazy="raise_on_sql"
    )
