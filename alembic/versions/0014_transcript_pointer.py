"""transcript pointer

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-10 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Generation pointer for the transcript/SRT pair on the object store
    # (Phase 2). Generation 0 with empty digests means nothing is published;
    # pre-existing rows get exactly that, and local mode never writes them.
    op.add_column(
        "episode",
        sa.Column(
            "transcript_generation",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
    )
    op.add_column(
        "episode",
        sa.Column(
            "transcript_sha256",
            sa.Text(),
            server_default=sa.text("''"),
            nullable=False,
        ),
    )
    op.add_column(
        "episode",
        sa.Column(
            "captions_sha256",
            sa.Text(),
            server_default=sa.text("''"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column("episode", "captions_sha256")
    op.drop_column("episode", "transcript_sha256")
    op.drop_column("episode", "transcript_generation")
