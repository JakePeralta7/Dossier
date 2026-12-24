"""face auto-assign suggest-only by default

Revision ID: 0023
Revises: 0022
Create Date: 2026-12-14 00:00:00.000000

Data-only: fitted face models gain an explicit
``auto_assign_enabled=false`` so assignment is suggest-only until an
operator opts in. Golden-set precision for unsupervised flips measured
below the bar, so absence of the flag no longer means enabled.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0023"
down_revision: str | None = "0022"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "UPDATE model SET metrics = jsonb_set("
        "metrics, '{thresholds,auto_assign_enabled}', 'false'::jsonb, true) "
        "WHERE kind = 'face' AND metrics->'thresholds' ? 'face_floor'"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE model SET metrics = jsonb_set("
        "metrics, '{thresholds,auto_assign_enabled}', 'true'::jsonb, true) "
        "WHERE kind = 'face' AND metrics->'thresholds' ? 'face_floor'"
    )