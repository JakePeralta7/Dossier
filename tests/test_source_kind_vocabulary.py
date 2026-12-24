"""One source-kind vocabulary across the ORM, the bundle and the services.

DB-free: the ORM type round-trips without a connection, and the ratchets read
source files and schema modules instead of rows.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args, get_type_hints
from uuid import uuid4

import pytest
from sqlalchemy import CheckConstraint
from sqlalchemy.dialects import postgresql

from app.api.schemas import models as models_schema
from app.api.schemas.episodes import SourceKindUpdate
from app.api.schemas.jobs import JobOut, JobStatus
from app.api.schemas.models import ModelOut
from app.core.enums import JobStatus as CoreJobStatus
from app.core.enums import ModelKind as CoreModelKind
from app.core.enums import SourceKind
from app.db.types import SourceKindText
from app.media import bundle
from app.media.bundle import BundleSource
from app.models.source import Source
from app.services.episode_dtos import SourceDTO

ROOT = Path(__file__).resolve().parents[1]
# ``CandidateAssessment.kind`` in speaker_evidence is the speaker-evidence
# vocabulary (mic/voiceprint/face_voice/asd/manual), not SourceKind; its
# "mic" member only shares a spelling with SourceKind.MIC.
RAW_KIND_EXCEPTIONS = {
    "app/services/speaker_evidence.py": "speaker-evidence vocabulary, not SourceKind",
}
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
    # The DDL must stay TEXT or alembic/versions/0001_initial.py would autogenerate
    # a type change.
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


def _raw_kind_comparisons(module: str) -> list[tuple[int, list[str]]]:
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
    return [
        (node.lineno, _raw_kind_constants(node))
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare) and _raw_kind_constants(node)
    ]


def test_no_raw_source_kind_comparisons() -> None:
    """Every app module speaks SourceKind, not its bare string values."""

    modules = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "app").rglob("*.py"))
    offenders: dict[str, list[tuple[int, list[str]]]] = {}
    for module in modules:
        if module in RAW_KIND_EXCEPTIONS:
            continue
        raw = _raw_kind_comparisons(module)
        if raw:
            offenders[module] = raw

    assert offenders == {}


def test_raw_kind_exceptions_are_still_needed() -> None:
    """A stale exception would silently widen the ratchet."""

    for module in RAW_KIND_EXCEPTIONS:
        assert _raw_kind_comparisons(module), module


# Ratchets: the API aliases are derived from the core enums instead of
# repeating their string values, so each vocabulary lives in one place.
ALIAS_MODULES = (
    ("app/api/schemas/jobs.py", "JobStatus", "CoreJobStatus"),
    ("app/api/schemas/models.py", "ModelKind", "CoreModelKind"),
)


def test_job_status_literal_is_the_core_enum() -> None:
    args = get_args(JobStatus)

    assert args == tuple(CoreJobStatus)
    assert all(isinstance(arg, CoreJobStatus) for arg in args)


def test_model_kind_literal_is_the_core_enum() -> None:
    args = get_args(models_schema.ModelKind)

    assert args == tuple(CoreModelKind)
    assert all(isinstance(arg, CoreModelKind) for arg in args)


def test_job_status_schema_stays_an_inline_enum() -> None:
    schema = JobOut.model_json_schema()["properties"]["status"]

    assert schema["enum"] == [status.value for status in CoreJobStatus]
    assert schema["type"] == "string"
    assert "$ref" not in schema


def test_source_kind_update_is_a_literal_of_core_enum_members() -> None:
    args = get_args(SourceKindUpdate.model_fields["kind"].annotation)

    assert args == (SourceKind.MIC, SourceKind.MIXED)
    assert all(isinstance(arg, SourceKind) for arg in args)


def test_source_kind_update_wire_schema_is_unchanged() -> None:
    schema = SourceKindUpdate.model_json_schema()["properties"]["kind"]

    assert schema["enum"] == [SourceKind.MIC.value, SourceKind.MIXED.value]
    assert schema["type"] == "string"
    assert SourceKindUpdate(kind="mic").kind is SourceKind.MIC
    with pytest.raises(ValueError):
        SourceKindUpdate(kind="angle")


def test_source_dto_kind_is_the_enum() -> None:
    assert get_type_hints(SourceDTO)["kind"] is SourceKind


def test_model_kind_schema_stays_an_inline_enum() -> None:
    schema = ModelOut.model_json_schema()["properties"]["kind"]

    assert schema["enum"] == [kind.value for kind in CoreModelKind]
    assert schema["type"] == "string"
    assert "$ref" not in schema


def test_job_status_wire_round_trip() -> None:
    job = JobOut(
        id=uuid4(),
        kind="ingest",
        status="queued",
        progress=0.0,
        message="",
        params={},
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    assert job.status == "queued"
    assert '"status":"queued"' in job.model_dump_json()


def test_model_kind_wire_round_trip() -> None:
    model = ModelOut(
        id=uuid4(),
        kind="voice",
        name="voice-v1",
        version="1",
        path="models/voice",
        normalized=False,
        metrics={},
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    assert model.kind == "voice"
    assert '"kind":"voice"' in model.model_dump_json()


@pytest.mark.parametrize(("module", "alias", "enum_name"), ALIAS_MODULES)
def test_api_alias_is_a_literal_of_core_enum_members(
    module: str, alias: str, enum_name: str
) -> None:
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == alias for target in node.targets)
    ]

    assert len(assignments) == 1
    value = assignments[0].value
    assert isinstance(value, ast.Subscript)
    assert isinstance(value.value, ast.Name) and value.value.id == "Literal"
    elements = value.slice.elts if isinstance(value.slice, ast.Tuple) else [value.slice]
    assert elements
    for element in elements:
        assert isinstance(element, ast.Attribute), ast.dump(element)
        assert isinstance(element.value, ast.Name) and element.value.id == enum_name
