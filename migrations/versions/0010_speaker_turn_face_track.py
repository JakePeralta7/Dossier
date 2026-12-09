"""speaker turn face track

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-09 12:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The program-angle face track behind speaker_turn.asd_score. Tracks are
    # recreated on every face run, so deleting one clears the link instead of
    # deleting the turn.
    op.add_column(
        "speaker_turn",
        sa.Column("face_track_id", sa.UUID(), nullable=True),
    )
    op.create_foreign_key(
        op.f("fk_speaker_turn_face_track_id_face_track"),
        "speaker_turn",
        "face_track",
        ["face_track_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        op.f("ix_speaker_turn_face_track_id"),
        "speaker_turn",
        ["face_track_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_speaker_turn_face_track_id"), table_name="speaker_turn"
    )
    op.drop_constraint(
        op.f("fk_speaker_turn_face_track_id_face_track"),
        "speaker_turn",
        type_="foreignkey",
    )
    op.drop_column("speaker_turn", "face_track_id")
