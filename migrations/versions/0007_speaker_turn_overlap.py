"""speaker turn overlap

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-09 12:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # True when another speaker cluster talked over this turn; NULL when the
    # producer did not report overlap (legacy rows, human edits).
    op.add_column(
        "speaker_turn",
        sa.Column("overlap", sa.Boolean(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("speaker_turn", "overlap")
