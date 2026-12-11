"""drop job.log_path

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-11 00:00:00.000000

The column was never written or read (always the empty-string server
default); the API field is removed with it.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_column("job", "log_path")


def downgrade() -> None:
    op.add_column(
        "job",
        sa.Column(
            "log_path",
            sa.Text(),
            server_default=sa.text("''"),
            nullable=False,
        ),
    )
