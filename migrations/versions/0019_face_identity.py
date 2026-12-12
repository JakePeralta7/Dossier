"""face identity clusters: per-track person assignment + operator grouping

Revision ID: 0019
Revises: 0018
Create Date: 2026-12-12 00:00:00.000000

Face identity attaches to a person separately from voice. ``face_track``
gains an operator grouping label (``operator_cluster``, NULL = no operator
opinion) and an exclusion flag for phantom tracks. The new
``face_identity_match`` table records one row per (episode, face track)
naming the person that track's identity cluster is mapped to, independently
of the voice-side ``person_match`` rows.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Face-cluster writes audit with their own actions; widen the match_event
    # action check to admit them (the downgrade restores the original set).
    op.drop_constraint("ck_match_event_action", "match_event", type_="check")
    op.create_check_constraint(
        "ck_match_event_action",
        "match_event",
        "action IN ('assign','confirm','unconfirm','merge','split',"
        "'face_assign','face_confirm','face_merge','face_split',"
        "'face_exclude','face_include')",
    )
    op.add_column(
        "face_track", sa.Column("operator_cluster", sa.Text(), nullable=True)
    )
    op.add_column(
        "face_track",
        sa.Column(
            "excluded", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
    )
    op.create_table(
        "face_identity_match",
        sa.Column(
            "id", sa.UUID(), server_default=sa.text("uuidv7()"), nullable=False
        ),
        sa.Column("episode_id", sa.UUID(), nullable=False),
        sa.Column("face_track_id", sa.UUID(), nullable=False),
        sa.Column("person_id", sa.UUID(), nullable=True),
        sa.Column(
            "confirmed", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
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
        sa.ForeignKeyConstraint(
            ["episode_id"],
            ["episode.id"],
            name=op.f("fk_face_identity_match_episode_id_episode"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["face_track_id"],
            ["face_track.id"],
            name=op.f("fk_face_identity_match_face_track_id_face_track"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["person.id"],
            name=op.f("fk_face_identity_match_person_id_person"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_face_identity_match")),
        sa.UniqueConstraint(
            "episode_id", "face_track_id", name=op.f("uq_face_identity_match_episode_id_face_track_id")
        ),
    )
    op.create_index(
        "ix_face_identity_match_person_id",
        "face_identity_match",
        ["person_id"],
        unique=False,
    )
    op.create_index(
        "ix_face_identity_match_face_track_id",
        "face_identity_match",
        ["face_track_id"],
        unique=False,
    )
    op.create_index(
        "ix_face_identity_match_episode_id",
        "face_identity_match",
        ["episode_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_face_identity_match_episode_id", table_name="face_identity_match")
    op.drop_index("ix_face_identity_match_face_track_id", table_name="face_identity_match")
    op.drop_index("ix_face_identity_match_person_id", table_name="face_identity_match")
    op.drop_table("face_identity_match")
    op.drop_column("face_track", "excluded")
    op.drop_column("face_track", "operator_cluster")
    op.drop_constraint("ck_match_event_action", "match_event", type_="check")
    op.create_check_constraint(
        "ck_match_event_action",
        "match_event",
        "action IN ('assign','confirm','unconfirm','merge','split')",
    )
