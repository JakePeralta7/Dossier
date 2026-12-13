"""turn speaker evidence trail and materialised turn attribution

Revision ID: 0022
Revises: 0021
Create Date: 2026-12-13 00:00:00.000000

Additive only: a new evidence table (one row per scored attempt at
naming a turn's speaker, manual operator rows surviving re-resolution)
and nullable materialised attribution columns on speaker_turn. Existing
rows read as "never resolved" until the resolution service runs.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0022"
down_revision: str | None = "0021"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KINDS = "'mic','voiceprint','face_voice','asd','manual','unattributed'"


def upgrade() -> None:
    op.add_column(
        "speaker_turn",
        sa.Column("resolved_person_id", sa.UUID(), nullable=True),
    )
    op.add_column(
        "speaker_turn",
        sa.Column("resolution_confidence", sa.Double(), nullable=True),
    )
    op.add_column(
        "speaker_turn",
        sa.Column("resolution_kind", sa.Text(), nullable=True),
    )
    op.create_foreign_key(
        op.f("fk_speaker_turn_resolved_person_id_person"),
        "speaker_turn",
        "person",
        ["resolved_person_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_check_constraint(
        "ck_speaker_turn_resolution_kind",
        "speaker_turn",
        f"resolution_kind IS NULL OR resolution_kind IN ({_KINDS})",
    )
    op.create_index(
        "ix_speaker_turn_resolved_person_id",
        "speaker_turn",
        ["resolved_person_id"],
        unique=False,
    )
    op.create_table(
        "turn_speaker_evidence",
        sa.Column(
            "id", sa.UUID(), server_default=sa.text("uuidv7()"), nullable=False
        ),
        sa.Column("turn_id", sa.UUID(), nullable=False),
        sa.Column("episode_id", sa.UUID(), nullable=False),
        sa.Column("person_id", sa.UUID(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("score", sa.Double(), nullable=True),
        sa.Column("detail", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("fingerprint", sa.Text(), nullable=True),
        sa.Column("run_id", sa.UUID(), nullable=True),
        sa.Column(
            "resolved_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            f"kind IN ({_KINDS})", name="ck_turn_speaker_evidence_kind"
        ),
        sa.ForeignKeyConstraint(
            ["turn_id"],
            ["speaker_turn.id"],
            name=op.f("fk_turn_speaker_evidence_turn_id_speaker_turn"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["episode_id"],
            ["episode.id"],
            name=op.f("fk_turn_speaker_evidence_episode_id_episode"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["person.id"],
            name=op.f("fk_turn_speaker_evidence_person_id_person"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_turn_speaker_evidence")),
    )
    op.create_index(
        "ix_turn_speaker_evidence_turn_id",
        "turn_speaker_evidence",
        ["turn_id"],
        unique=False,
    )
    op.create_index(
        "ix_turn_speaker_evidence_episode_id",
        "turn_speaker_evidence",
        ["episode_id"],
        unique=False,
    )
    op.create_index(
        "ix_turn_speaker_evidence_person_id",
        "turn_speaker_evidence",
        ["person_id"],
        unique=False,
    )
    op.create_index(
        "uq_turn_speaker_evidence_manual_per_turn",
        "turn_speaker_evidence",
        ["turn_id"],
        unique=True,
        postgresql_where=sa.text("kind = 'manual'"),
    )


def downgrade() -> None:
    op.drop_table("turn_speaker_evidence")
    op.drop_index(
        "ix_speaker_turn_resolved_person_id", table_name="speaker_turn"
    )
    op.drop_constraint(
        "ck_speaker_turn_resolution_kind", "speaker_turn", type_="check"
    )
    op.drop_constraint(
        op.f("fk_speaker_turn_resolved_person_id_person"),
        "speaker_turn",
        type_="foreignkey",
    )
    op.drop_column("speaker_turn", "resolution_kind")
    op.drop_column("speaker_turn", "resolution_confidence")
    op.drop_column("speaker_turn", "resolved_person_id")