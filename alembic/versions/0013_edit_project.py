"""edit project

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-10 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # One project per episode; head_revision is the last published revision.
    op.create_table(
        "edit_project",
        sa.Column(
            "id", sa.UUID(), server_default=sa.text("uuidv7()"), nullable=False
        ),
        sa.Column("episode_id", sa.UUID(), nullable=False),
        sa.Column(
            "head_revision",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["episode_id"],
            ["episode.id"],
            name=op.f("fk_edit_project_episode_id_episode"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_edit_project")),
        sa.UniqueConstraint("episode_id", name=op.f("uq_edit_project_episode_id")),
    )
    # Immutable project bytes: the row is metadata, the file lives in the
    # episode workspace and `path` is POSIX-relative there.
    op.create_table(
        "edit_project_revision",
        sa.Column(
            "id", sa.UUID(), server_default=sa.text("uuidv7()"), nullable=False
        ),
        sa.Column("project_id", sa.UUID(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("base_revision", sa.Integer(), nullable=True),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "source IN ('worker','web')",
            name=op.f("ck_edit_project_revision_source"),
        ),
        sa.ForeignKeyConstraint(
            ["project_id"],
            ["edit_project.id"],
            name=op.f("fk_edit_project_revision_project_id_edit_project"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_edit_project_revision")),
        sa.UniqueConstraint(
            "project_id",
            "revision",
            name=op.f("uq_edit_project_revision_project_id_revision"),
        ),
    )
    op.create_index(
        "ix_edit_project_revision_project_id",
        "edit_project_revision",
        ["project_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_edit_project_revision_project_id",
        table_name="edit_project_revision",
    )
    op.drop_table("edit_project_revision")
    op.drop_table("edit_project")
