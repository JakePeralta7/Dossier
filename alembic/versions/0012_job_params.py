"""job params

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-10 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Validated task keyword arguments, so the reconciler can re-enqueue a job
    # from its row instead of guessing from episode_id. Rows created before
    # this migration keep '{}': they are re-enqueued only when their task has
    # no required parameter the row cannot supply.
    op.add_column(
        "job",
        sa.Column(
            "params",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column("job", "params")
