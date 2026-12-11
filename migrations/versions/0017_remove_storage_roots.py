"""remove storage-root ingest; S3 upload only

Revision ID: 0017
Revises: 0016
Create Date: 2026-12-11 00:00:00.000000

Storage-root/reference ingest is removed entirely: episodes are created
only by uploading files, whose masters land in the bucket. The columns
that recorded an external media root (``episode.media_root`` /
``episode.media_path``, ``source.root``) and the ``episode.storage``
managed/reference discriminator (with its check constraint) have no
remaining readers once the reference branches are gone, so they are
dropped. This revision must only run once no reference rows remain
(every master already in the bucket); it does not convert anything.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("ck_episode_storage", "episode", type_="check")
    op.drop_column("episode", "media_path")
    op.drop_column("episode", "media_root")
    op.drop_column("episode", "storage")
    op.drop_column("source", "root")


def downgrade() -> None:
    op.add_column(
        "source",
        sa.Column("root", sa.Text(), nullable=False, server_default=sa.text("''")),
    )
    op.add_column(
        "episode",
        sa.Column(
            "storage",
            sa.Text(),
            nullable=False,
            server_default=sa.text("'managed'"),
        ),
    )
    op.add_column(
        "episode",
        sa.Column(
            "media_root", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
    )
    op.add_column(
        "episode",
        sa.Column(
            "media_path", sa.Text(), nullable=False, server_default=sa.text("''")
        ),
    )
    op.create_check_constraint(
        "ck_episode_storage",
        "episode",
        "storage IN ('managed','reference')",
    )
