"""episode speaker audit: expected vs detected speech per roster person

Revision ID: 0021
Revises: 0020
Create Date: 2026-12-13 00:00:00.000000

Lost-speaker audit for diarization: one row per (episode, person) with
the speech seconds expected from mic truth versus the speech seconds
detected in materialised, person-matched turns. Additive table only;
rows are recomputed by TrackService.audit_episode_speakers.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0021"
down_revision: str | None = "0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "episode_speaker_audit",
        sa.Column(
            "id", sa.UUID(), server_default=sa.text("uuidv7()"), nullable=False
        ),
        sa.Column("episode_id", sa.UUID(), nullable=False),
        sa.Column("person_id", sa.UUID(), nullable=False),
        sa.Column("expected_speech_s", sa.Double(), nullable=False),
        sa.Column("detected_speech_s", sa.Double(), nullable=False),
        sa.Column(
            "detected", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column("reason", sa.Text(), nullable=False),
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
            "expected_speech_s >= 0", name="ck_episode_speaker_audit_expected_nonneg"
        ),
        sa.CheckConstraint(
            "detected_speech_s >= 0", name="ck_episode_speaker_audit_detected_nonneg"
        ),
        sa.CheckConstraint(
            "reason IN ('ok','lost','low_activity','no_speech')",
            name="ck_episode_speaker_audit_reason",
        ),
        sa.ForeignKeyConstraint(
            ["episode_id"],
            ["episode.id"],
            name=op.f("fk_episode_speaker_audit_episode_id_episode"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["person.id"],
            name=op.f("fk_episode_speaker_audit_person_id_person"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_episode_speaker_audit")),
        sa.UniqueConstraint(
            "episode_id",
            "person_id",
            name="uq_episode_speaker_audit_episode_id_person_id",
        ),
    )
    op.create_index(
        "ix_episode_speaker_audit_episode_id",
        "episode_speaker_audit",
        ["episode_id"],
        unique=False,
    )
    op.create_index(
        "ix_episode_speaker_audit_person_id",
        "episode_speaker_audit",
        ["person_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_episode_speaker_audit_person_id", table_name="episode_speaker_audit"
    )
    op.drop_index(
        "ix_episode_speaker_audit_episode_id", table_name="episode_speaker_audit"
    )
    op.drop_table("episode_speaker_audit")
