"""The migration is the thing under test: upgrade -> check -> downgrade -> up.

Runs against a dedicated ``dossier_test_migrations`` database so the shared
``dossier_test`` database used by the other suites is never disturbed.
"""

from __future__ import annotations

import psycopg
from alembic import command
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from tests.conftest import TEST_DATABASE_URL, alembic_config

MIGRATIONS_DB = "dossier_test_migrations"
EXPECTED_TABLES = {
    "episode",
    "face_track",
    "faceprint",
    "job",
    "label",
    "match_event",
    "mic",
    "model",
    "person",
    "person_match",
    "seat",
    "show",
    "source",
    "speaker_turn",
    "voiceprint",
}
EXPECTED_HNSW = {"face_track_hnsw", "faceprint_hnsw", "voiceprint_hnsw"}
EXPECTED_BIOMETRIC_FK_INDEXES = {
    "ix_voiceprint_episode_id",
    "ix_faceprint_episode_id",
}


def _migration_url() -> str:
    url = make_url(TEST_DATABASE_URL).set(database=MIGRATIONS_DB)
    return url.render_as_string(hide_password=False)


def _ensure_database(name: str) -> None:
    url = make_url(TEST_DATABASE_URL)
    admin_url = url.set(drivername="postgresql", database="postgres")
    with psycopg.connect(admin_url.render_as_string(hide_password=False), autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
        ).fetchone()
        if not exists:
            from psycopg import sql

            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def _table_names(engine) -> set[str]:  # type: ignore[no-untyped-def]
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
            )
        )
        return {row[0] for row in rows}


def test_upgrade_check_downgrade_upgrade() -> None:
    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)

    # Start from a clean database even if a previous run stopped mid-cycle.
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    command.check(config)

    engine = create_engine(url, poolclass=NullPool)
    try:
        assert _table_names(engine) == EXPECTED_TABLES | {"alembic_version"}

        with engine.connect() as connection:
            extensions = {
                row[0]
                for row in connection.execute(text("SELECT extname FROM pg_extension"))
            }
            assert {"vector", "pg_trgm", "citext"} <= extensions

            hnsw = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' AND indexdef ILIKE '%USING hnsw%'"
                    )
                )
            }
            assert hnsw == EXPECTED_HNSW

            biometric_indexes = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' "
                        "AND indexname IN ('ix_voiceprint_episode_id', "
                        "'ix_faceprint_episode_id')"
                    )
                )
            }
            assert biometric_indexes == EXPECTED_BIOMETRIC_FK_INDEXES

            turn_face_index = connection.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = 'public' AND tablename = 'speaker_turn' "
                    "AND indexname = 'ix_speaker_turn_face_track_id'"
                )
            ).scalar()
            assert turn_face_index == "ix_speaker_turn_face_track_id"
            turn_face_delete = connection.execute(
                text(
                    "SELECT confdeltype FROM pg_constraint "
                    "WHERE conname = 'fk_speaker_turn_face_track_id_face_track'"
                )
            ).scalar_one()
            # 'n' is ON DELETE SET NULL: a re-run of face detection must not
            # delete the speaker turns.
            assert turn_face_delete == "n"

            columns = {
                (row[0], row[1])
                for row in connection.execute(
                    text(
                        "SELECT table_name, column_name "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public'"
                    )
                )
            }
            assert {
                ("source", "stream_index"),
                ("source", "root"),
                ("source", "role"),
                ("episode", "storage"),
                ("episode", "workspace"),
                ("episode", "media_root"),
                ("episode", "media_path"),
                ("speaker_turn", "face_track_id"),
            } <= columns

            nulls_not_distinct = connection.execute(
                text(
                    "SELECT i.indnullsnotdistinct FROM pg_index i "
                    "JOIN pg_class c ON c.oid = i.indexrelid "
                    "WHERE c.relname = 'uq_job_input'"
                )
            ).scalar()
            assert nulls_not_distinct is True

            vector_types = {
                (row[0], row[1]): row[2]
                for row in connection.execute(
                    text(
                        "SELECT c.relname, a.attname, "
                        "format_type(a.atttypid, a.atttypmod) "
                        "FROM pg_class c "
                        "JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "JOIN pg_attribute a ON a.attrelid = c.oid "
                        "WHERE n.nspname = 'public' AND c.relkind = 'r' "
                        "AND a.attnum > 0 AND NOT a.attisdropped "
                        "AND format_type(a.atttypid, a.atttypmod) LIKE 'vector%'"
                    )
                )
            }
            assert vector_types == {
                ("voiceprint", "embedding"): "vector(192)",
                ("faceprint", "embedding"): "vector(512)",
                ("face_track", "embedding"): "vector(512)",
            }

            uuid_defaults = connection.execute(
                text(
                    "SELECT column_default FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND column_name = 'id' "
                    "AND table_name = 'show'"
                )
            ).scalar_one()
            assert "uuidv7()" in uuid_defaults
    finally:
        engine.dispose()

    command.downgrade(config, "base")
    engine = create_engine(url, poolclass=NullPool)
    try:
        assert _table_names(engine) == {"alembic_version"}
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)
