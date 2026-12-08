"""face track landmarks

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-08 13:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Five normalised [x, y] points from the track's highest-score detection;
    # NULL for tracks detected without usable landmarks.
    op.add_column(
        "face_track",
        sa.Column(
            "landmarks",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("face_track", "landmarks")
