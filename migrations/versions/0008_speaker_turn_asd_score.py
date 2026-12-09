"""speaker turn ASD score

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-09 12:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Maximum in-turn Light-ASD frame score over the program angle's face
    # tracks; NULL when no track overlaps the turn or no frame falls inside.
    op.add_column(
        "speaker_turn",
        sa.Column("asd_score", sa.REAL(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("speaker_turn", "asd_score")
