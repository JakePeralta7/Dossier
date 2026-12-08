"""identity integrity: cascade matches and audit identity writes

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-08 12:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # A deleted person must not leave confirmed matches behind with a NULL
    # person_id. The constraint keeps its conventional name.
    op.drop_constraint(
        "fk_person_match_person_id_person", "person_match", type_="foreignkey"
    )
    op.create_foreign_key(
        "fk_person_match_person_id_person",
        "person_match",
        "person",
        ["person_id"],
        ["id"],
        ondelete="CASCADE",
    )

    op.create_table(
        "match_event",
        sa.Column(
            "id", sa.UUID(), server_default=sa.text("uuidv7()"), nullable=False
        ),
        sa.Column("episode_id", sa.UUID(), nullable=False),
        sa.Column("cluster", sa.Text(), nullable=False),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column("person_id", sa.UUID(), nullable=True),
        sa.Column("face_track_id", sa.UUID(), nullable=True),
        sa.Column("from_cluster", sa.Text(), nullable=True),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "action IN ('assign','confirm','unconfirm','merge','split')",
            name="ck_match_event_action",
        ),
        sa.ForeignKeyConstraint(
            ["episode_id"],
            ["episode.id"],
            name=op.f("fk_match_event_episode_id_episode"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["face_track_id"],
            ["face_track.id"],
            name=op.f("fk_match_event_face_track_id_face_track"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["person.id"],
            name=op.f("fk_match_event_person_id_person"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_match_event")),
    )
    op.create_index(
        "ix_match_event_episode_id_created_at",
        "match_event",
        ["episode_id", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_match_event_episode_id_created_at", table_name="match_event"
    )
    op.drop_table("match_event")

    op.drop_constraint(
        "fk_person_match_person_id_person", "person_match", type_="foreignkey"
    )
    op.create_foreign_key(
        "fk_person_match_person_id_person",
        "person_match",
        "person",
        ["person_id"],
        ["id"],
        ondelete="SET NULL",
    )
