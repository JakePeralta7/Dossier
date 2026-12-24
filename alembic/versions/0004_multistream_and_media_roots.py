"""multi-stream sources and external media roots

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-08 01:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "source",
        sa.Column("stream_index", sa.Integer(), nullable=True),
    )
    op.add_column(
        "source",
        sa.Column(
            "root", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
    )
    op.add_column(
        "source",
        sa.Column(
            "role", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
    )
    op.create_check_constraint(
        "ck_source_stream_index",
        "source",
        "stream_index IS NULL OR stream_index >= 0",
    )

    op.add_column(
        "episode",
        sa.Column(
            "storage",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'managed'"),
        ),
    )
    op.add_column(
        "episode",
        sa.Column(
            "workspace", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
    )
    op.add_column(
        "episode",
        sa.Column(
            "media_root", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
    )
    op.add_column(
        "episode",
        sa.Column(
            "media_path", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
    )
    op.create_check_constraint(
        "ck_episode_storage",
        "episode",
        "storage IN ('managed','reference')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_episode_storage", "episode", type_="check")
    op.drop_column("episode", "media_path")
    op.drop_column("episode", "media_root")
    op.drop_column("episode", "workspace")
    op.drop_column("episode", "storage")

    op.drop_constraint("ck_source_stream_index", "source", type_="check")
    op.drop_column("source", "role")
    op.drop_column("source", "root")
    op.drop_column("source", "stream_index")
