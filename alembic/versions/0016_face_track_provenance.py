"""face track embedding provenance and detections

Revision ID: 0016
Revises: 0015
Create Date: 2026-12-11 00:00:00.000000

``embedding_model``/``embedding_dim`` record which face backend produced a
track's embedding and that backend's raw (pre-padding) output width;
``detections`` stores every accepted cluster member in timestamp order.
All three are nullable with no backfill: pre-0016 rows read as legacy
(unknown provenance, no stored detections) by their consumers.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0016"
down_revision: str | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "face_track",
        sa.Column("embedding_model", sa.Text(), nullable=True),
    )
    op.add_column(
        "face_track",
        sa.Column("embedding_dim", sa.Integer(), nullable=True),
    )
    op.add_column(
        "face_track",
        sa.Column(
            "detections",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("face_track", "detections")
    op.drop_column("face_track", "embedding_dim")
    op.drop_column("face_track", "embedding_model")
