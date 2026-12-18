"""One source-kind vocabulary across the ORM, the bundle and the services.

DB-free: the ORM type round-trips without a connection, and the ratchets read
source files and schema modules instead of rows.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import get_args, get_type_hints

import pytest
from sqlalchemy import CheckConstraint
from sqlalchemy.dialects import postgresql

from app.api.schemas import models as models_schema
from app.api.schemas.jobs import JobStatus
from app.core.enums import JobStatus as CoreJobStatus
from app.core.enums import ModelKind as CoreModelKind
from app.core.enums import SourceKind
from app.db.types import SourceKindText
from app.media import bundle
from app.media.bundle import BundleSource
from app.models.source import Source

ROOT = Path(__file__).resolve().parents[1]
SCOPED_MODULES = (
    "app/media/bundle.py",
    "app/services/ingest_store.py",
    "app/services/selection.py",
    "app/services/track_diarize.py",
    "app/services/match_mic.py",
)
KIND_VALUES = frozenset(kind.value for kind in SourceKind)
ENUM_CHECK = "kind IN (" + ",".join(f"'{kind.value}'" for kind in SourceKind) + ")"
HISTORICAL_CHECK = "kind IN ('angle','mic','mixed')"


def test_source_kind_text_round_trips() -> None:
    column_type = SourceKindText()

    assert column_type.process_result_value("mic", None) is SourceKind.MIC
    assert column_type.process_bind_param(SourceKind.MIC, None) == "mic"
    assert column_type.process_result_value(None, None) is None
    assert column_type.process_bind_param(None, None) is None

    with pytest.raises(ValueError):
        column_type.process_result_value("speaker", None)
    with pytest.raises(ValueError):
        column_type.process_bind_param("speaker", None)


def test_source_kind_column_stays_text_with_the_enum_check() -> None:
    column_type = Source.__table__.c.kind.type

    assert isinstance(column_type, SourceKindText)
    # The DDL must stay TEXT or migrations/0001 would autogenerate a type change.
    assert str(column_type.compile(dialect=postgresql.dialect())) == "TEXT"

    checks = {
        constraint.name: str(constraint.sqltext)
        for constraint in Source.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }
    assert checks["ck_source_kind"] == HISTORICAL_CHECK
    assert checks["ck_source_kind"] == ENUM_CHECK


def test_the_source_kind_check_is_derived_from_the_enum() -> None:
    from app.models.source import _SOURCE_KIND_CHECK

    assert _SOURCE_KIND_CHECK == ENUM_CHECK


def test_bundle_kind_names_are_enum_aliases() -> None:
    assert bundle.KIND_ANGLE is SourceKind.ANGLE
    assert bundle.KIND_MIC is SourceKind.MIC
    assert bundle.KIND_MIXED is SourceKind.MIXED


def test_bundle_source_kind_is_typed_as_the_enum() -> None:
    assert get_type_hints(BundleSource)["kind"] is SourceKind


def _raw_kind_constants(node: ast.AST) -> list[str]:
    return [
        child.value
        for child in ast.walk(node)
        if isinstance(child, ast.Constant)
        and isinstance(child.value, str)
        and child.value in KIND_VALUES
    ]


@pytest.mark.parametrize("module", SCOPED_MODULES)
def test_no_raw_source_kind_comparisons(module: str) -> None:
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))

    offenders = [
        (node.lineno, _raw_kind_constants(node))
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare) and _raw_kind_constants(node)
    ]

    assert offenders == []


# Ratchets: the duplicate Literals are deferred (mypy and the generated
# OpenAPI artifact block deriving them), so pin them to the core enums.
def test_job_status_literal_matches_the_core_enum() -> None:
    assert get_args(JobStatus) == tuple(status.value for status in CoreJobStatus)


def test_model_kind_literal_matches_the_core_enum() -> None:
    assert get_args(models_schema.ModelKind) == tuple(kind.value for kind in CoreModelKind)
