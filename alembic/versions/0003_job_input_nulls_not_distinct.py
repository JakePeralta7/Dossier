"""job input unique index treats NULL episodes as equal

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-08 00:10:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_index(
        "uq_job_input",
        table_name="job",
        postgresql_where=sa.text("input_hash <> ''"),
    )
    op.create_index(
        "uq_job_input",
        "job",
        ["episode_id", "kind", "input_hash"],
        unique=True,
        postgresql_where=sa.text("input_hash <> ''"),
        postgresql_nulls_not_distinct=True,
    )


def downgrade() -> None:
    op.drop_index(
        "uq_job_input",
        table_name="job",
        postgresql_where=sa.text("input_hash <> ''"),
        postgresql_nulls_not_distinct=True,
    )
    op.create_index(
        "uq_job_input",
        "job",
        ["episode_id", "kind", "input_hash"],
        unique=True,
        postgresql_where=sa.text("input_hash <> ''"),
    )
