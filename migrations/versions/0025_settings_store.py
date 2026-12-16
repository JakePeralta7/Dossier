"""settings store tables: runtime settings, encrypted secrets, setup state

Revision ID: 0025
Revises: 0024
Create Date: 2026-12-16 00:00:00.000000

Expand-only: new ``settings_values``, ``settings_secrets`` and
``settings_state`` tables replace the file-based settings/secrets/setup
marker store. Existing tables and rows are untouched; downgrade drops only
the three new tables. The singleton state row is seeded at revision 0.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0025"
down_revision: str | None = "0024"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "settings_state",
        sa.Column("id", sa.SmallInteger(), server_default=sa.text("1"), nullable=False),
        sa.Column("revision", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("setup_completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("legacy_imported_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_by", sa.Text(), nullable=True),
        sa.CheckConstraint("id = 1", name="ck_settings_state_singleton"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_settings_state")),
    )
    op.create_table(
        "settings_values",
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("value", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_by", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("key", name=op.f("pk_settings_values")),
    )
    op.create_table(
        "settings_secrets",
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("ciphertext", sa.Text(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("updated_by", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("key", name=op.f("pk_settings_secrets")),
    )
    op.execute(sa.text("INSERT INTO settings_state (id, revision) VALUES (1, 0)"))


def downgrade() -> None:
    op.drop_table("settings_secrets")
    op.drop_table("settings_values")
    op.drop_table("settings_state")
