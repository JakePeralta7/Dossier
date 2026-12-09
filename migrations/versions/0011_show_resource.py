"""show resource

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-09 12:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # A show-scoped catalog of validated assets (font, end card, brand, SFX).
    # There is no default catalog: an empty table is the normal start state.
    op.create_table(
        "show_resource",
        sa.Column(
            "id", sa.UUID(), server_default=sa.text("uuidv7()"), nullable=False
        ),
        sa.Column("show_id", sa.UUID(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", postgresql.CITEXT(), nullable=False),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("mime", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.Column("storage_path", sa.Text(), nullable=False),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "kind IN ('font','end_card','brand','sfx')",
            name=op.f("ck_show_resource_kind"),
        ),
        sa.ForeignKeyConstraint(
            ["show_id"],
            ["show.id"],
            name=op.f("fk_show_resource_show_id_show"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_show_resource")),
    )
    op.create_index(
        "uq_show_resource_active_name",
        "show_resource",
        ["show_id", "kind", "name"],
        unique=True,
        postgresql_where=sa.text("archived_at IS NULL"),
    )
    op.create_index(
        "ix_show_resource_show_id_kind",
        "show_resource",
        ["show_id", "kind"],
        unique=False,
    )
    op.create_index(
        "ix_show_resource_sha256", "show_resource", ["sha256"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_show_resource_sha256", table_name="show_resource")
    op.drop_index("ix_show_resource_show_id_kind", table_name="show_resource")
    op.drop_index(
        "uq_show_resource_active_name",
        table_name="show_resource",
        postgresql_where=sa.text("archived_at IS NULL"),
    )
    op.drop_table("show_resource")
