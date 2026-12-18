"""Startup vocabulary guard: app.core.enums vs the ORM CHECK constraints.

Every closed vocabulary in ``app/core/enums.py`` must mirror its named ORM
``CHECK`` constraint. These checks are pure metadata reads, so the module
overrides conftest's Postgres migration fixture with a no-op.
"""

from __future__ import annotations

import pytest
from sqlalchemy import CheckConstraint, Column, Integer, MetaData, Table

from app import checks
from app.core import enums


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure metadata reads; skip conftest's Postgres migration."""


def _metadata_with(table: str, name: str, sql: str) -> MetaData:
    metadata = MetaData()
    Table(table, metadata, Column("kind", Integer), CheckConstraint(sql, name=name))
    return metadata


def test_orm_vocabularies_match_the_enums() -> None:
    assert checks.vocabulary_errors() == []


def test_every_core_enum_is_mapped() -> None:
    assert set(checks._enum_classes()) == set(checks._VOCABULARY_CONSTRAINTS)


def test_mismatched_check_list_is_reported() -> None:
    metadata = _metadata_with("source", "ck_source_kind", "kind IN ('angle','mixed')")

    errors = checks._vocabulary_errors(
        metadata,
        {"SourceKind": enums.SourceKind},
        {"SourceKind": ("source", "ck_source_kind")},
    )

    assert len(errors) == 1
    error = errors[0]
    assert "SourceKind" in error
    assert "source.ck_source_kind" in error
    for value in ("angle", "mic", "mixed"):
        assert f"'{value}'" in error


def test_missing_table_is_reported() -> None:
    errors = checks._vocabulary_errors(
        MetaData(),
        {"SourceKind": enums.SourceKind},
        {"SourceKind": ("source", "ck_source_kind")},
    )

    assert len(errors) == 1
    assert "SourceKind" in errors[0]
    assert "source" in errors[0]
    assert "does not exist" in errors[0]


def test_missing_constraint_is_reported() -> None:
    metadata = MetaData()
    Table("source", metadata, Column("kind", Integer))

    errors = checks._vocabulary_errors(
        metadata,
        {"SourceKind": enums.SourceKind},
        {"SourceKind": ("source", "ck_source_kind")},
    )

    assert len(errors) == 1
    assert "SourceKind" in errors[0]
    assert "ck_source_kind" in errors[0]


def test_unparsable_constraint_is_reported() -> None:
    metadata = _metadata_with("source", "ck_source_kind", "kind <> 'angle'")

    errors = checks._vocabulary_errors(
        metadata,
        {"SourceKind": enums.SourceKind},
        {"SourceKind": ("source", "ck_source_kind")},
    )

    assert len(errors) == 1
    assert "SourceKind" in errors[0]
    assert "IN (...)" in errors[0]


def test_unmapped_enum_is_reported() -> None:
    metadata = _metadata_with("source", "ck_source_kind", "kind IN ('angle','mic','mixed')")

    errors = checks._vocabulary_errors(
        metadata,
        {"SourceKind": enums.SourceKind, "JobStatus": enums.JobStatus},
        {"SourceKind": ("source", "ck_source_kind")},
    )

    assert len(errors) == 1
    assert "JobStatus" in errors[0]


def test_stale_mapping_is_reported() -> None:
    metadata = _metadata_with("source", "ck_source_kind", "kind IN ('angle','mic','mixed')")

    errors = checks._vocabulary_errors(
        metadata,
        {"SourceKind": enums.SourceKind},
        {
            "SourceKind": ("source", "ck_source_kind"),
            "GhostKind": ("ghost", "ck_ghost_kind"),
        },
    )

    assert len(errors) == 1
    assert "GhostKind" in errors[0]


def test_registry_validation_includes_vocabulary_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        checks, "vocabulary_errors", lambda metadata=None: ["sentinel-vocabulary-error"]
    )

    assert "sentinel-vocabulary-error" in checks.validate_registries()
