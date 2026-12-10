"""EditProject: the canonical FilmCraft project and its immutable revisions.

One ``edit_project`` row per episode owns the head revision counter; every
saved ``.fcproj`` is an ``edit_project_revision`` row describing an immutable
file under the episode workspace. The rows carry metadata only (hash, size,
POSIX-relative path): the bytes live in the workspace so the dataset can move
as one unit.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UpdatedAtMixin, UUIDPrimaryKeyMixin
from app.models.registry import register_model


@register_model("edit_project")
class EditProject(UUIDPrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, Base):
    __tablename__ = "edit_project"
    __table_args__ = (UniqueConstraint("episode_id"),)

    episode_id: Mapped[UUID] = mapped_column(
        ForeignKey("episode.id", ondelete="CASCADE"), nullable=False
    )
    # The newest published revision; 0 until the first store commits.
    head_revision: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )


@register_model("edit_project_revision")
class EditProjectRevision(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "edit_project_revision"
    __table_args__ = (
        CheckConstraint(
            "source IN ('worker','web')",
            name="ck_edit_project_revision_source",
        ),
        UniqueConstraint("project_id", "revision"),
        Index("ix_edit_project_revision_project_id", "project_id"),
    )

    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("edit_project.id", ondelete="CASCADE"), nullable=False
    )
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    # Exactly ``worker`` (a FilmCraft build) or ``web`` (an editor save-back).
    source: Mapped[str] = mapped_column(Text, nullable=False)
    # The client's base for a web save; NULL for a worker build.
    base_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # POSIX-relative under the episode workspace, e.g.
    # ``analysis/edit/revisions/000001.fcproj``. Never a host path.
    path: Mapped[str] = mapped_column(Text, nullable=False)


__all__ = ["EditProject", "EditProjectRevision"]
