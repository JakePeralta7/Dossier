"""season grouping for episodes

Revision ID: 0018
Revises: 0017
Create Date: 2026-12-11 00:00:00.000000

Seasons are free-text names (CITEXT, unique per show) grouping a show's
episodes. ``episode.season_id`` is nullable with ON DELETE SET NULL:
episodes created before seasons existed start unseasoned, and deleting a
season unseasons its episodes rather than deleting them. No backfill.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "season",
        sa.Column(
            "id", sa.UUID(), server_default=sa.text("uuidv7()"), nullable=False
        ),
        sa.Column("show_id", sa.UUID(), nullable=False),
        sa.Column("name", postgresql.CITEXT(), nullable=False),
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
            ["show_id"],
            ["show.id"],
            name=op.f("fk_season_show_id_show"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_season")),
        sa.UniqueConstraint(
            "show_id", "name", name=op.f("uq_season_show_id_name")
        ),
    )
    op.create_index(
        "ix_season_show_id", "season", ["show_id"], unique=False
    )
    op.add_column(
        "episode", sa.Column("season_id", sa.UUID(), nullable=True)
    )
    op.create_foreign_key(
        "fk_episode_season_id_season",
        "episode",
        "season",
        ["season_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_episode_season_id", "episode", ["season_id"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_episode_season_id", table_name="episode")
    op.drop_constraint(
        "fk_episode_season_id_season", "episode", type_="foreignkey"
    )
    op.drop_column("episode", "season_id")
    op.drop_index("ix_season_show_id", table_name="season")
    op.drop_table("season")
