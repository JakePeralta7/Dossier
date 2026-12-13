"""seat provenance: derived vs manual origin

Revision ID: 0020
Revises: 0019
Create Date: 2026-12-13 00:00:00.000000

Seat derivation must be able to delete/recompute seats it derived when
their source assignments change, without ever clobbering an operator's
manual seat adjustment. That requires knowing who wrote a row. The seat
table has no provenance column, and ``confidence`` cannot be overloaded
for it (it is exported as a confidence value), so this additive column
is the smallest mechanism: ``origin`` is ``'derived'`` for rows written
by cluster derivation and ``'manual'`` for operator adjustments.
Existing rows backfill to ``'manual'`` — the conservative default,
because derivation must never delete a row of unknown provenance.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "seat",
        sa.Column(
            "origin", sa.Text(), server_default=sa.text("'manual'"), nullable=False
        ),
    )
    op.create_check_constraint(
        "ck_seat_origin", "seat", "origin IN ('derived','manual')"
    )


def downgrade() -> None:
    op.drop_constraint("ck_seat_origin", "seat", type_="check")
    op.drop_column("seat", "origin")