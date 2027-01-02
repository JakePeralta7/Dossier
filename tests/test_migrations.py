"""The migration is the thing under test: upgrade -> check -> downgrade -> up.

Runs against a dedicated ``dossier_test_migrations`` database so the shared
``dossier_test`` database used by the other suites is never disturbed.
"""

from __future__ import annotations

import psycopg
import pytest
from alembic import command
from quoin_devtools.testing import quote_identifier
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import NullPool

from tests.conftest import TEST_DATABASE_URL, alembic_config

MIGRATIONS_DB = "dossier_test_migrations"
EXPECTED_TABLES = {
    "auth_sessions",
    "auth_tokens",
    "auth_users",
    "edit_project",
    "edit_project_revision",
    "episode",
    "face_identity_match",
    "face_track",
    "faceprint",
    "job",
    "label",
    "match_event",
    "mic",
    "model",
    "person",
    "person_match",
    "season",
    "seat",
    "show",
    "show_resource",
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
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        if not exists:
            conn.execute(f"CREATE DATABASE {quote_identifier(name)}")


def _table_names(engine) -> set[str]:  # type: ignore[no-untyped-def]
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
            )
        )
        return {row[0] for row in rows}


def _fresh_head():
    """Reset the migrations DB to head; return (config, engine, url)."""

    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    command.check(config)
    return config, create_engine(url, poolclass=NullPool), url


@pytest.mark.slow
def test_head_tables_extensions_vectors_and_uuid() -> None:
    _config, engine, _url = _fresh_head()
    try:
        # Superset, not equality: new tables may be added by later revisions.
        assert EXPECTED_TABLES | {"alembic_version"} <= _table_names(engine)

        with engine.connect() as connection:
            extensions = {
                row[0] for row in connection.execute(text("SELECT extname FROM pg_extension"))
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
                ("job", "params"),
                ("source", "stream_index"),
                ("source", "role"),
                ("episode", "workspace"),
                ("episode", "season_id"),
                ("season", "id"),
                ("season", "show_id"),
                ("season", "name"),
                ("season", "created_at"),
                ("season", "updated_at"),
                ("episode", "transcript_generation"),
                ("episode", "transcript_sha256"),
                ("episode", "captions_sha256"),
                ("speaker_turn", "face_track_id"),
                ("show_resource", "show_id"),
                ("show_resource", "kind"),
                ("show_resource", "name"),
                ("show_resource", "filename"),
                ("show_resource", "mime"),
                ("show_resource", "size_bytes"),
                ("show_resource", "sha256"),
                ("show_resource", "storage_path"),
                # ORM attribute `details` is mapped to the `metadata` column.
                ("show_resource", "metadata"),
                ("show_resource", "archived_at"),
                ("show_resource", "created_at"),
                ("show_resource", "updated_at"),
            } <= columns
            assert ("show_resource", "details") not in columns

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


def test_speaker_turn_face_track_fk_set_null() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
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
    finally:
        engine.dispose()


def test_job_params_shape_0012() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            # job.params: JSONB, NOT NULL and defaulted so pre-0012 rows stay
            # valid after the upgrade.
            job_params_type, job_params_nullable, job_params_default = connection.execute(
                text(
                    "SELECT data_type, is_nullable, column_default "
                    "FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'job' "
                    "AND column_name = 'params'"
                )
            ).one()
            assert job_params_type == "jsonb"
            assert job_params_nullable == "NO"
            assert "'{}'::jsonb" in job_params_default

            nulls_not_distinct = connection.execute(
                text(
                    "SELECT i.indnullsnotdistinct FROM pg_index i "
                    "JOIN pg_class c ON c.oid = i.indexrelid "
                    "WHERE c.relname = 'uq_job_input'"
                )
            ).scalar()
            assert nulls_not_distinct is True
    finally:
        engine.dispose()


@pytest.mark.slow
def test_edit_project_schema_0013() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            edit_columns = {
                (row[0], row[1], row[2])
                for row in connection.execute(
                    text(
                        "SELECT table_name, column_name, data_type "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name IN "
                        "('edit_project', 'edit_project_revision')"
                    )
                )
            }
            assert edit_columns == {
                ("edit_project", "id", "uuid"),
                ("edit_project", "episode_id", "uuid"),
                ("edit_project", "head_revision", "integer"),
                ("edit_project", "created_at", "timestamp with time zone"),
                ("edit_project", "updated_at", "timestamp with time zone"),
                ("edit_project_revision", "id", "uuid"),
                ("edit_project_revision", "project_id", "uuid"),
                ("edit_project_revision", "revision", "integer"),
                ("edit_project_revision", "source", "text"),
                ("edit_project_revision", "base_revision", "integer"),
                ("edit_project_revision", "schema_version", "integer"),
                ("edit_project_revision", "sha256", "text"),
                ("edit_project_revision", "size_bytes", "bigint"),
                ("edit_project_revision", "path", "text"),
                ("edit_project_revision", "created_at", "timestamp with time zone"),
            }

            edit_head_default = connection.execute(
                text(
                    "SELECT column_default, is_nullable "
                    "FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'edit_project' "
                    "AND column_name = 'head_revision'"
                )
            ).one()
            assert edit_head_default == ("0", "NO")

            edit_source_check = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'ck_edit_project_revision_source'"
                )
            ).scalar_one()
            assert "worker" in edit_source_check
            assert "web" in edit_source_check

            edit_uniques = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT conname FROM pg_constraint "
                        "WHERE contype = 'u' AND conname IN "
                        "('uq_edit_project_episode_id', "
                        "'uq_edit_project_revision_project_id_revision')"
                    )
                )
            }
            assert edit_uniques == {
                "uq_edit_project_episode_id",
                "uq_edit_project_revision_project_id_revision",
            }

            for constraint in (
                "fk_edit_project_episode_id_episode",
                "fk_edit_project_revision_project_id_edit_project",
            ):
                assert (
                    connection.execute(
                        text("SELECT confdeltype FROM pg_constraint WHERE conname = :name"),
                        {"name": constraint},
                    ).scalar_one()
                    == "c"
                )

            revision_indexes = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' "
                        "AND tablename = 'edit_project_revision'"
                    )
                )
            }
            assert "ix_edit_project_revision_project_id" in revision_indexes
    finally:
        engine.dispose()


def test_transcript_pointer_shape_0014() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            # 0014: transcript pointer columns, defaulted so pre-0014 episode
            # rows read as "nothing published" (generation 0, empty digests).
            pointer_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'episode' "
                        "AND column_name IN ('transcript_generation', "
                        "'transcript_sha256', 'captions_sha256')"
                    )
                )
            }
            assert pointer_columns == {
                "transcript_generation": ("integer", "NO", "0"),
                "transcript_sha256": ("text", "NO", "''::text"),
                "captions_sha256": ("text", "NO", "''::text"),
            }
    finally:
        engine.dispose()


@pytest.mark.slow
def test_show_resource_schema() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            resource_indexes = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' AND tablename = 'show_resource'"
                    )
                )
            }
            assert {
                "uq_show_resource_active_name",
                "ix_show_resource_show_id_kind",
                "ix_show_resource_sha256",
            } <= resource_indexes
            active_name_index = connection.execute(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE schemaname = 'public' "
                    "AND indexname = 'uq_show_resource_active_name'"
                )
            ).scalar_one()
            # Archived revisions are exempt, so replace keeps its history.
            assert "UNIQUE" in active_name_index.upper()
            assert "archived_at IS NULL" in active_name_index

            resource_delete = connection.execute(
                text(
                    "SELECT confdeltype FROM pg_constraint "
                    "WHERE conname = 'fk_show_resource_show_id_show'"
                )
            ).scalar_one()
            # 'c' is ON DELETE CASCADE: an archived blob row dies with its show.
            assert resource_delete == "c"

            resource_kind_check = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'ck_show_resource_kind'"
                )
            ).scalar_one()
            for kind in ("font", "end_card", "brand", "sfx"):
                assert kind in resource_kind_check

            resource_metadata_default = connection.execute(
                text(
                    "SELECT column_default FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'show_resource' "
                    "AND column_name = 'metadata'"
                )
            ).scalar_one()
            assert "'{}'::jsonb" in resource_metadata_default
    finally:
        engine.dispose()


@pytest.mark.slow
def test_face_track_provenance_shape_0016() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            # 0016: face-track provenance/detections, all nullable, no defaults.
            provenance_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'face_track' "
                        "AND column_name IN ('embedding_model', "
                        "'embedding_dim', 'detections')"
                    )
                )
            }
            assert provenance_columns == {
                "embedding_model": ("text", "YES", None),
                "embedding_dim": ("integer", "YES", None),
                "detections": ("jsonb", "YES", None),
            }
    finally:
        engine.dispose()


def test_storage_columns_removed_0017() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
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
            # 0017: storage-root columns and the storage check are gone
            # (storage is S3 upload only; the columns had no readers left).
            assert {
                ("source", "root"),
                ("episode", "storage"),
                ("episode", "media_root"),
                ("episode", "media_path"),
            }.isdisjoint(columns)
            storage_check = connection.execute(
                text("SELECT count(*) FROM pg_constraint WHERE conname = 'ck_episode_storage'")
            ).scalar_one()
            assert storage_check == 0
    finally:
        engine.dispose()


def test_speaker_audit_schema_0021() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            # 0021: lost-speaker audit. One row per (episode, person);
            # rows die with their episode or person (CASCADE); speech
            # totals are non-negative and reason is a closed set.
            audit_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'episode_speaker_audit'"
                    )
                )
            }
            assert audit_columns == {
                "id": ("uuid", "NO", "uuidv7()"),
                "episode_id": ("uuid", "NO", None),
                "person_id": ("uuid", "NO", None),
                "expected_speech_s": ("double precision", "NO", None),
                "detected_speech_s": ("double precision", "NO", None),
                "detected": ("boolean", "NO", "false"),
                "reason": ("text", "NO", None),
                "created_at": ("timestamp with time zone", "NO", "now()"),
                "updated_at": ("timestamp with time zone", "NO", "now()"),
            }

            audit_unique = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'uq_episode_speaker_audit_episode_id_person_id'"
                )
            ).scalar_one()
            assert "UNIQUE" in audit_unique
            assert "episode_id" in audit_unique
            assert "person_id" in audit_unique

            for constraint in (
                "fk_episode_speaker_audit_episode_id_episode",
                "fk_episode_speaker_audit_person_id_person",
            ):
                assert (
                    connection.execute(
                        text("SELECT confdeltype FROM pg_constraint WHERE conname = :name"),
                        {"name": constraint},
                    ).scalar_one()
                    == "c"
                )

            reason_check = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'ck_episode_speaker_audit_reason'"
                )
            ).scalar_one()
            assert "lost" in reason_check
            assert "low_activity" in reason_check
    finally:
        engine.dispose()


def test_turn_speaker_evidence_schema_0022() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            # 0022: evidence trail + materialised attribution columns.
            columns = {
                row[0]: (row[1], row[2])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'turn_speaker_evidence'"
                    )
                )
            }
            assert set(columns) == {
                "id",
                "turn_id",
                "episode_id",
                "person_id",
                "kind",
                "score",
                "detail",
                "fingerprint",
                "run_id",
                "resolved_at",
            }
            assert columns["person_id"] == ("uuid", "YES")
            assert columns["turn_id"] == ("uuid", "NO")
            turn_columns = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'speaker_turn' "
                        "AND column_name IN ('resolved_person_id', "
                        "'resolution_confidence', 'resolution_kind')"
                    )
                )
            }
            assert turn_columns == {
                "resolved_person_id",
                "resolution_confidence",
                "resolution_kind",
            }
            indexes = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes WHERE schemaname = 'public' "
                        "AND tablename = 'turn_speaker_evidence'"
                    )
                )
            }
            assert {
                "ix_turn_speaker_evidence_turn_id",
                "ix_turn_speaker_evidence_episode_id",
                "ix_turn_speaker_evidence_person_id",
                "uq_turn_speaker_evidence_manual_per_turn",
            } <= indexes
            for constraint, expected in (
                ("fk_turn_speaker_evidence_turn_id_speaker_turn", "c"),
                ("fk_turn_speaker_evidence_episode_id_episode", "c"),
                ("fk_turn_speaker_evidence_person_id_person", "n"),
                ("fk_speaker_turn_resolved_person_id_person", "n"),
            ):
                assert (
                    connection.execute(
                        text("SELECT confdeltype FROM pg_constraint WHERE conname = :name"),
                        {"name": constraint},
                    ).scalar_one()
                    == expected
                )
            kind_check = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'ck_turn_speaker_evidence_kind'"
                )
            ).scalar_one()
            assert "manual" in kind_check and "unattributed" in kind_check
    finally:
        engine.dispose()


def test_face_auto_assign_suggest_only_0023() -> None:
    """0023 flips fitted face rows to suggest-only; downgrade restores true."""
    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)
    command.downgrade(config, "base")
    command.upgrade(config, "0022")
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO model (kind, name, version, path, metrics) VALUES "
                    "('face', 'sface', 'fitted', '', "
                    '\'{"thresholds": {"face_floor": 0.65, "face_margin": 0.06}}\'::jsonb) '
                    "RETURNING id"
                )
            ).scalar_one()
            connection.execute(
                text(
                    "INSERT INTO model (kind, name, version, path, metrics) VALUES "
                    "('face', 'sface', 'unfitted', '', "
                    '\'{"thresholds": {"match_floor": 0.65}}\'::jsonb)'
                )
            )
            connection.execute(
                text(
                    "INSERT INTO model (kind, name, version, path, metrics) VALUES "
                    "('voice', 'eres2net', 'v1', '', "
                    '\'{"thresholds": {"face_floor": 0.65}}\'::jsonb)'
                )
            )
    finally:
        engine.dispose()
    command.upgrade(config, "0023")
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            flag = connection.execute(
                text(
                    "SELECT metrics->'thresholds'->>'auto_assign_enabled' "
                    "FROM model WHERE version = 'fitted'"
                )
            ).scalar_one()
            assert flag == "false"
            untouched = connection.execute(
                text(
                    "SELECT metrics->'thresholds'->>'auto_assign_enabled' "
                    "FROM model WHERE version = 'unfitted'"
                )
            ).scalar_one()
            assert untouched is None
            voice_flag = connection.execute(
                text(
                    "SELECT metrics->'thresholds'->>'auto_assign_enabled' "
                    "FROM model WHERE kind = 'voice'"
                )
            ).scalar_one()
            assert voice_flag is None
    finally:
        engine.dispose()
    command.downgrade(config, "0022")
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            flag = connection.execute(
                text(
                    "SELECT metrics->'thresholds'->>'auto_assign_enabled' "
                    "FROM model WHERE version = 'fitted'"
                )
            ).scalar_one()
            assert flag == "true"
    finally:
        engine.dispose()
    command.upgrade(config, "head")
    command.check(config)


def test_season_schema_0018() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            # 0018: season grouping. One name per show (CITEXT unique);
            # seasons die with their show (CASCADE) while episodes are
            # merely unseasoned (SET NULL).
            season_indexes = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' AND tablename = 'season'"
                    )
                )
            }
            assert {"ix_season_show_id", "uq_season_show_id_name"} <= season_indexes

            season_unique = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'uq_season_show_id_name'"
                )
            ).scalar_one()
            assert "UNIQUE" in season_unique
            assert "show_id" in season_unique
            assert "name" in season_unique

            episode_season_index = connection.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = 'public' AND tablename = 'episode' "
                    "AND indexname = 'ix_episode_season_id'"
                )
            ).scalar()
            assert episode_season_index == "ix_episode_season_id"

            for constraint, expected in (
                ("fk_season_show_id_show", "c"),
                ("fk_episode_season_id_season", "n"),
            ):
                assert (
                    connection.execute(
                        text("SELECT confdeltype FROM pg_constraint WHERE conname = :name"),
                        {"name": constraint},
                    ).scalar_one()
                    == expected
                )

            season_id_column = connection.execute(
                text(
                    "SELECT data_type, is_nullable FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'episode' "
                    "AND column_name = 'season_id'"
                )
            ).one()
            assert tuple(season_id_column) == ("uuid", "YES")
    finally:
        engine.dispose()


def test_face_identity_schema_0019() -> None:
    _config, engine, _url = _fresh_head()
    try:
        with engine.connect() as connection:
            # 0019: face identity attaches to a person separately from voice.
            # One assignment row per (episode, face track); rows die with
            # their episode, track or person (CASCADE), and the match_event
            # action check admits the face-cluster audit actions.
            fim_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'face_identity_match'"
                    )
                )
            }
            assert fim_columns == {
                "id": ("uuid", "NO", "uuidv7()"),
                "episode_id": ("uuid", "NO", None),
                "face_track_id": ("uuid", "NO", None),
                "person_id": ("uuid", "YES", None),
                "confirmed": ("boolean", "NO", "false"),
                "created_at": ("timestamp with time zone", "NO", "now()"),
                "updated_at": ("timestamp with time zone", "NO", "now()"),
            }

            track_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'face_track' "
                        "AND column_name IN ('operator_cluster', 'excluded')"
                    )
                )
            }
            assert track_columns == {
                "operator_cluster": ("text", "YES", None),
                "excluded": ("boolean", "NO", "false"),
            }

            fim_unique = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'uq_face_identity_match_episode_id_face_track_id'"
                )
            ).scalar_one()
            assert "UNIQUE" in fim_unique
            assert "episode_id" in fim_unique
            assert "face_track_id" in fim_unique

            for constraint in (
                "fk_face_identity_match_episode_id_episode",
                "fk_face_identity_match_face_track_id_face_track",
                "fk_face_identity_match_person_id_person",
            ):
                assert (
                    connection.execute(
                        text("SELECT confdeltype FROM pg_constraint WHERE conname = :name"),
                        {"name": constraint},
                    ).scalar_one()
                    == "c"
                )

            event_action_check = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'ck_match_event_action'"
                )
            ).scalar_one()
            for action in (
                "assign",
                "confirm",
                "face_assign",
                "face_confirm",
                "face_merge",
                "face_split",
                "face_exclude",
                "face_include",
            ):
                assert action in event_action_check
    finally:
        engine.dispose()


def test_downgrade_to_base_removes_tables_and_reupgrades() -> None:
    config, engine, url = _fresh_head()
    engine.dispose()

    command.downgrade(config, "base")
    engine = create_engine(url, poolclass=NullPool)
    try:
        assert _table_names(engine) == {"alembic_version"}
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)


@pytest.mark.slow
def test_transcript_pointer_columns_on_a_populated_database() -> None:
    """0014 upgrade defaults existing episode rows; downgrade drops cleanly."""

    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)

    command.downgrade(config, "base")
    command.upgrade(config, "0013")
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            show_id = connection.execute(
                text("INSERT INTO show (name) VALUES ('pointer-show') RETURNING id")
            ).scalar_one()
            connection.execute(
                text("INSERT INTO episode (show_id, title) VALUES (:show_id, 'populated')"),
                {"show_id": show_id},
            )
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            row = connection.execute(
                text(
                    "SELECT transcript_generation, transcript_sha256, "
                    "captions_sha256 FROM episode WHERE title = 'populated'"
                )
            ).one()
            assert tuple(row) == (0, "", "")
    finally:
        engine.dispose()

    command.downgrade(config, "0013")
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            columns = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'episode'"
                    )
                )
            }
            assert "transcript_generation" not in columns
            assert "transcript_sha256" not in columns
            assert "captions_sha256" not in columns
            # The populated row itself survives the downgrade.
            assert (
                connection.execute(
                    text("SELECT count(*) FROM episode WHERE title = 'populated'")
                ).scalar_one()
                == 1
            )
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)


def test_face_track_provenance_columns_on_a_populated_database() -> None:
    """0016 adds nullable provenance columns without backfilling legacy rows."""
    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)

    command.downgrade(config, "base")
    command.upgrade(config, "0015")
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            show_id = connection.execute(
                text("INSERT INTO show (name) VALUES ('provenance-show') RETURNING id")
            ).scalar_one()
            episode_id = connection.execute(
                text(
                    "INSERT INTO episode (show_id, title) "
                    "VALUES (:show_id, 'populated') RETURNING id"
                ),
                {"show_id": show_id},
            ).scalar_one()
            source_id = connection.execute(
                text(
                    "INSERT INTO source (episode_id, kind, key, path) "
                    "VALUES (:episode_id, 'angle', 'cam0', 'cam0.mp4') RETURNING id"
                ),
                {"episode_id": episode_id},
            ).scalar_one()
            connection.execute(
                text(
                    "INSERT INTO face_track "
                    "(episode_id, source_id, start_s, end_s, cx, cy, w, h) "
                    "VALUES (:episode_id, :source_id, 0, 1, 0.5, 0.4, 0.2, 0.2)"
                ),
                {"episode_id": episode_id, "source_id": source_id},
            )
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            row = connection.execute(
                text("SELECT embedding_model, embedding_dim, detections FROM face_track")
            ).one()
            # No backfill: the pre-0016 row reads as legacy (all NULL).
            assert tuple(row) == (None, None, None)
    finally:
        engine.dispose()

    command.downgrade(config, "0015")
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            columns = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'face_track'"
                    )
                )
            }
            assert "embedding_model" not in columns
            assert "embedding_dim" not in columns
            assert "detections" not in columns
            assert connection.execute(text("SELECT count(*) FROM face_track")).scalar_one() == 1
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)


def test_season_schema_on_a_populated_database() -> None:
    """0018 adds season + nullable episode.season_id with no backfill.

    Pre-0018 episodes start unseasoned; deleting a season unseasons its
    episodes (SET NULL) instead of deleting them; the downgrade drops
    both the table and the column while episodes survive.
    """
    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)

    command.downgrade(config, "base")
    command.upgrade(config, "0017")
    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            show_id = connection.execute(
                text("INSERT INTO show (name) VALUES ('season-show') RETURNING id")
            ).scalar_one()
            episode_id = connection.execute(
                text(
                    "INSERT INTO episode (show_id, title) "
                    "VALUES (:show_id, 'populated') RETURNING id"
                ),
                {"show_id": show_id},
            ).scalar_one()
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)
    engine = create_engine(url, poolclass=NullPool)
    try:
        assert "season" in _table_names(engine)
        with engine.begin() as connection:
            # No backfill: the pre-0018 episode reads as unseasoned.
            assert (
                connection.execute(
                    text("SELECT season_id FROM episode WHERE title = 'populated'")
                ).scalar_one()
                is None
            )
            season_id = connection.execute(
                text(
                    "INSERT INTO season (show_id, name) VALUES (:show_id, 'Season 1') RETURNING id"
                ),
                {"show_id": show_id},
            ).scalar_one()
            connection.execute(
                text("UPDATE episode SET season_id = :season_id WHERE id = :id"),
                {"season_id": season_id, "id": episode_id},
            )
        # The (show_id, name) unique is CITEXT: a case-variant duplicate
        # for the same show is rejected.
        try:
            with engine.begin() as connection:
                connection.execute(
                    text("INSERT INTO season (show_id, name) VALUES (:show_id, 'season 1')"),
                    {"show_id": show_id},
                )
        except IntegrityError:
            pass
        else:
            raise AssertionError("duplicate season name for one show was accepted")
        with engine.begin() as connection:
            # Deleting the season unseasons the episode; it is not deleted.
            connection.execute(
                text("DELETE FROM season WHERE id = :season_id"),
                {"season_id": season_id},
            )
            row = connection.execute(
                text("SELECT season_id FROM episode WHERE title = 'populated'")
            ).one()
            assert tuple(row) == (None,)
    finally:
        engine.dispose()

    command.downgrade(config, "0017")
    engine = create_engine(url, poolclass=NullPool)
    try:
        assert "season" not in _table_names(engine)
        with engine.connect() as connection:
            columns = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'episode'"
                    )
                )
            }
            assert "season_id" not in columns
            # The populated row itself survives the downgrade.
            assert (
                connection.execute(
                    text("SELECT count(*) FROM episode WHERE title = 'populated'")
                ).scalar_one()
                == 1
            )
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)


def test_auth_tables_schema_0024() -> None:
    """0024 adds auth_users/auth_sessions only; downgrade drops just those."""

    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)
    command.downgrade(config, "base")
    command.upgrade(config, "0023")
    engine = create_engine(url, poolclass=NullPool)
    try:
        before_tables = _table_names(engine)
        assert "auth_users" not in before_tables
        assert "auth_sessions" not in before_tables
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO show (name) VALUES ('auth-existing-show')"))
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)
    engine = create_engine(url, poolclass=NullPool)
    try:
        assert before_tables | {"auth_users", "auth_sessions"} <= _table_names(engine)
        with engine.connect() as connection:
            auth_user_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'auth_users'"
                    )
                )
            }
            assert auth_user_columns == {
                "id": ("uuid", "NO", "uuidv7()"),
                "oidc_issuer": ("text", "NO", None),
                "oidc_subject": ("text", "NO", None),
                "email": ("text", "YES", None),
                "name": ("text", "YES", None),
                "preferred_username": ("text", "YES", None),
                "created_at": ("timestamp with time zone", "NO", "now()"),
            }

            auth_session_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'auth_sessions'"
                    )
                )
            }
            assert auth_session_columns == {
                "token_hash": ("text", "NO", None),
                "user_id": ("uuid", "NO", None),
                "csrf_token": ("text", "NO", None),
                "created_at": ("timestamp with time zone", "NO", "now()"),
                "last_seen_at": ("timestamp with time zone", "NO", "now()"),
                "expires_at": ("timestamp with time zone", "NO", None),
            }

            identity_unique = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'uq_auth_users_oidc_issuer_oidc_subject'"
                )
            ).scalar_one()
            assert "UNIQUE" in identity_unique
            assert "oidc_issuer" in identity_unique
            assert "oidc_subject" in identity_unique

            session_pk = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'pk_auth_sessions'"
                )
            ).scalar_one()
            assert "PRIMARY KEY (token_hash)" in session_pk

            session_fk = connection.execute(
                text(
                    "SELECT confdeltype FROM pg_constraint "
                    "WHERE conname = 'fk_auth_sessions_user_id_auth_users'"
                )
            ).scalar_one()
            # 'c' is ON DELETE CASCADE: sessions die with their user.
            assert session_fk == "c"

            session_indexes = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' AND tablename = 'auth_sessions'"
                    )
                )
            }
            assert {
                "ix_auth_sessions_user_id",
                "ix_auth_sessions_expires_at",
            } <= session_indexes

            assert (
                connection.execute(
                    text("SELECT count(*) FROM show WHERE name = 'auth-existing-show'")
                ).scalar_one()
                == 1
            )
    finally:
        engine.dispose()

    command.downgrade(config, "0023")
    engine = create_engine(url, poolclass=NullPool)
    try:
        after_tables = _table_names(engine)
        assert after_tables == before_tables
        assert "auth_users" not in after_tables
        assert "auth_sessions" not in after_tables
        with engine.connect() as connection:
            assert (
                connection.execute(
                    text("SELECT count(*) FROM show WHERE name = 'auth-existing-show'")
                ).scalar_one()
                == 1
            )
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)


def test_settings_store_schema_0025() -> None:
    """0025 adds settings tables and seeds the singleton; downgrade drops only them."""

    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)
    command.downgrade(config, "base")
    command.upgrade(config, "0024")
    engine = create_engine(url, poolclass=NullPool)
    try:
        before_tables = _table_names(engine)
        assert "settings_state" not in before_tables
        assert "settings_values" not in before_tables
        assert "settings_secrets" not in before_tables
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO show (name) VALUES ('settings-existing-show')"))
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)
    engine = create_engine(url, poolclass=NullPool)
    try:
        assert before_tables | {
            "settings_state",
            "settings_values",
            "settings_secrets",
        } <= _table_names(engine)
        with engine.connect() as connection:
            state_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'settings_state'"
                    )
                )
            }
            assert state_columns == {
                "id": ("smallint", "NO", "1"),
                "revision": ("bigint", "NO", "0"),
                "setup_completed_at": ("timestamp with time zone", "YES", None),
                "legacy_imported_at": ("timestamp with time zone", "YES", None),
                "updated_at": ("timestamp with time zone", "NO", "now()"),
                "updated_by": ("text", "YES", None),
            }
            value_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'settings_values'"
                    )
                )
            }
            assert value_columns == {
                "key": ("text", "NO", None),
                "value": ("jsonb", "NO", None),
                "updated_at": ("timestamp with time zone", "NO", "now()"),
                "updated_by": ("text", "YES", None),
            }
            secret_columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'settings_secrets'"
                    )
                )
            }
            assert secret_columns == {
                "key": ("text", "NO", None),
                "ciphertext": ("text", "NO", None),
                "updated_at": ("timestamp with time zone", "NO", "now()"),
                "updated_by": ("text", "YES", None),
            }
            seed = connection.execute(
                text(
                    "SELECT id, revision, setup_completed_at, legacy_imported_at "
                    "FROM settings_state"
                )
            ).one()
            assert tuple(seed) == (1, 0, None, None)
            singleton = connection.execute(
                text(
                    "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conname = 'ck_settings_state_singleton'"
                )
            ).scalar_one()
            assert "id = 1" in singleton
            assert (
                connection.execute(
                    text("SELECT count(*) FROM show WHERE name = 'settings-existing-show'")
                ).scalar_one()
                == 1
            )
    finally:
        engine.dispose()

    command.downgrade(config, "0024")
    engine = create_engine(url, poolclass=NullPool)
    try:
        after_tables = _table_names(engine)
        assert after_tables == before_tables
        assert "settings_state" not in after_tables
        assert "settings_values" not in after_tables
        assert "settings_secrets" not in after_tables
        with engine.connect() as connection:
            assert (
                connection.execute(
                    text("SELECT count(*) FROM show WHERE name = 'settings-existing-show'")
                ).scalar_one()
                == 1
            )
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)


def test_auth_tokens_schema_0026() -> None:
    """0026 adds auth_tokens only; downgrade drops just it, existing rows survive."""

    _ensure_database(MIGRATIONS_DB)
    url = _migration_url()
    config = alembic_config(url)
    command.downgrade(config, "base")
    command.upgrade(config, "0025")
    engine = create_engine(url, poolclass=NullPool)
    try:
        before_tables = _table_names(engine)
        assert "auth_tokens" not in before_tables
        with engine.begin() as connection:
            connection.execute(text("INSERT INTO show (name) VALUES ('tokens-existing-show')"))
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)
    engine = create_engine(url, poolclass=NullPool)
    try:
        assert before_tables | {"auth_tokens"} <= _table_names(engine)
        with engine.begin() as connection:
            columns = {
                row[0]: (row[1], row[2], row[3])
                for row in connection.execute(
                    text(
                        "SELECT column_name, data_type, is_nullable, column_default "
                        "FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = 'auth_tokens'"
                    )
                )
            }
            assert columns["id"] == ("uuid", "NO", "uuidv7()")
            assert columns["user_id"] == ("uuid", "NO", None)
            assert columns["name"] == ("text", "NO", None)
            assert columns["token_hash"] == ("text", "NO", None)
            scopes_type, scopes_nullable, scopes_default = columns["scopes"]
            assert (scopes_type, scopes_nullable) == ("ARRAY", "NO")
            assert "read" in str(scopes_default)
            assert columns["last_used_at"] == (
                "timestamp with time zone",
                "YES",
                None,
            )
            assert columns["expires_at"] == ("timestamp with time zone", "NO", None)
            assert columns["revoked_at"] == ("timestamp with time zone", "YES", None)
            assert columns["created_at"] == (
                "timestamp with time zone",
                "NO",
                "now()",
            )
            assert columns["updated_at"] == (
                "timestamp with time zone",
                "NO",
                "now()",
            )

            constraints = {
                row[0]: row[1]
                for row in connection.execute(
                    text(
                        "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
                        "WHERE conrelid = 'auth_tokens'::regclass"
                    )
                )
            }
            assert "PRIMARY KEY (id)" in constraints["pk_auth_tokens"]
            assert "UNIQUE (token_hash)" in constraints["uq_auth_tokens_token_hash"]
            assert "ON DELETE CASCADE" in constraints["fk_auth_tokens_user_id_auth_users"]
            assert "char_length(token_hash) = 64" in constraints["ck_auth_tokens_token_hash_length"]
            assert "scopes" in constraints["ck_auth_tokens_scopes"]

            indexes = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' AND tablename = 'auth_tokens'"
                    )
                )
            }
            assert {
                "pk_auth_tokens",
                "uq_auth_tokens_token_hash",
                "ix_auth_tokens_user_id",
                "ix_auth_tokens_expires_at",
            } <= indexes

            user_id = connection.execute(
                text(
                    "INSERT INTO auth_users (oidc_issuer, oidc_subject) "
                    "VALUES ('https://issuer.example.test', 'token-owner') RETURNING id"
                )
            ).scalar_one()
            inserted = connection.execute(
                text(
                    "INSERT INTO auth_tokens (user_id, name, token_hash, expires_at) "
                    "VALUES (:user_id, 'default-scope', :hash, now() + interval '90 days') "
                    "RETURNING scopes"
                ),
                {"user_id": user_id, "hash": "a" * 64},
            ).scalar_one()
            assert list(inserted) == ["read"]
            connection.execute(text("DELETE FROM auth_users WHERE id = :id"), {"id": user_id})
            assert connection.execute(text("SELECT count(*) FROM auth_tokens")).scalar_one() == 0
            assert (
                connection.execute(
                    text("SELECT count(*) FROM show WHERE name = 'tokens-existing-show'")
                ).scalar_one()
                == 1
            )
    finally:
        engine.dispose()

    command.downgrade(config, "0025")
    engine = create_engine(url, poolclass=NullPool)
    try:
        after_tables = _table_names(engine)
        assert after_tables == before_tables
        assert "auth_tokens" not in after_tables
        with engine.connect() as connection:
            assert (
                connection.execute(
                    text("SELECT count(*) FROM show WHERE name = 'tokens-existing-show'")
                ).scalar_one()
                == 1
            )
    finally:
        engine.dispose()

    command.upgrade(config, "head")
    command.check(config)
