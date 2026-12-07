"""Startup and CI schema/registry checks.

``--schema-only`` inspects the live database through a synchronous engine (the
migration URL if set) and never imports a detection or embedding backend. The
full check validates the model/repository registries too and leaves a seam for
backend output-shape checks in M3.

Usage::

    python -m app.checks --schema-only
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from app.db.base import Base
from app.models.registry import MODEL_REGISTRY
from app.repositories.registry import REPOSITORY_REGISTRY

EXPECTED_EXTENSIONS = ("vector", "pg_trgm", "citext")

EXPECTED_VECTOR_DIMS: dict[tuple[str, str], int] = {
    ("voiceprint", "embedding"): 192,
    ("faceprint", "embedding"): 512,
    ("face_track", "embedding"): 512,
}

_FALLBACK_TYPE_NAMES = {
    "varchar": "character varying",
    "timestamptz": "timestamp with time zone",
}


def _import_registrations() -> None:
    # Import surfaces are part of the contract: an unimported module is an
    # unregistered module.
    import app.models  # noqa: F401
    import app.repositories  # noqa: F401


def validate_registries() -> list[str]:
    """Return a list of human-readable registry errors (empty means good)."""
    _import_registrations()
    errors: list[str] = []

    mapper_classes = {mapper.class_ for mapper in Base.registry.mappers}
    registered_classes = {model for _, model in MODEL_REGISTRY.items()}

    missing_from_registry = mapper_classes - registered_classes
    for cls in sorted(missing_from_registry, key=lambda c: c.__name__):
        errors.append(f"mapped class {cls.__name__} is not in MODEL_REGISTRY")

    unmapped = registered_classes - mapper_classes
    for cls in sorted(unmapped, key=lambda c: c.__name__):
        errors.append(f"MODEL_REGISTRY entry {cls.__name__} is not a mapped class")

    for name, model in MODEL_REGISTRY.items():
        if model.__tablename__ != name:
            errors.append(
                f"MODEL_REGISTRY[{name!r}] points at table {model.__tablename__!r}"
            )
        if model not in REPOSITORY_REGISTRY:
            errors.append(f"model {name!r} has no registered repository")

    registered_repos = {model for model, _ in REPOSITORY_REGISTRY.items()}
    for model, repo in REPOSITORY_REGISTRY.items():
        if model not in registered_classes:
            errors.append(
                f"repository {repo.__name__} serves unregistered model "
                f"{model.__name__}"
            )
        if repo.model is not model:
            errors.append(
                f"repository {repo.__name__} declares model {repo.model.__name__}, "
                f"registered for {model.__name__}"
            )

    for model in registered_classes:
        if model not in registered_repos:
            errors.append(f"model {model.__name__} is missing from REPOSITORY_REGISTRY")

    if errors:
        return errors

    vector_errors = _validate_vector_columns()
    return vector_errors


def _validate_vector_columns() -> list[str]:
    from pgvector.sqlalchemy import Vector

    errors: list[str] = []
    seen: set[tuple[str, str]] = set()
    for table in Base.metadata.sorted_tables:
        for column in table.columns:
            if isinstance(column.type, Vector):
                key = (table.name, column.name)
                seen.add(key)
                expected = EXPECTED_VECTOR_DIMS.get(key)
                if expected is None:
                    errors.append(f"unexpected vector column {table.name}.{column.name}")
                elif column.type.dim != expected:
                    errors.append(
                        f"{table.name}.{column.name} is vector({column.type.dim}), "
                        f"expected vector({expected})"
                    )
    for key in EXPECTED_VECTOR_DIMS:
        if key not in seen:
            errors.append(f"missing expected vector column {key[0]}.{key[1]}")
    return errors


def _sync_url() -> str:
    from app.config import settings

    url = settings.migration_database_url or settings.database_url
    if url.startswith("postgresql+asyncpg://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql+asyncpg://")
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


def _normalize_type(value: str) -> str:
    normalized = " ".join(value.strip().lower().split())
    for short, long in _FALLBACK_TYPE_NAMES.items():
        normalized = normalized.replace(short, long)
    return normalized


def _expected_columns() -> dict[tuple[str, str], str]:
    from sqlalchemy.dialects import postgresql

    dialect = postgresql.dialect()
    expected: dict[tuple[str, str], str] = {}
    for table in Base.metadata.sorted_tables:
        for column in table.columns:
            expected[(table.name, column.name)] = _normalize_type(
                column.type.compile(dialect=dialect)
            )
    return expected


def check_schema() -> int:
    """Compare the live database to model metadata. Returns a process code."""
    expected_tables = set(Base.metadata.tables)
    expected_columns = _expected_columns()
    engine = create_engine(_sync_url(), poolclass=NullPool)
    errors: list[str] = []
    try:
        with engine.connect() as connection:
            extensions = {
                row[0]
                for row in connection.execute(text("SELECT extname FROM pg_extension"))
            }
            for extension in EXPECTED_EXTENSIONS:
                if extension not in extensions:
                    errors.append(f"extension {extension!r} is not installed")

            tables = {
                row[0]
                for row in connection.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
                    )
                )
            }
            for table in sorted(expected_tables - tables):
                errors.append(f"missing table {table!r}")
            for table in sorted(tables - expected_tables):
                if table != "alembic_version":
                    errors.append(f"unexpected table {table!r}")

            rows = connection.execute(
                text(
                    "SELECT c.relname, a.attname, "
                    "format_type(a.atttypid, a.atttypmod) "
                    "FROM pg_class c "
                    "JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "JOIN pg_attribute a ON a.attrelid = c.oid "
                    "WHERE n.nspname = 'public' AND c.relkind = 'r' "
                    "AND a.attnum > 0 AND NOT a.attisdropped"
                )
            )
            actual_columns = {
                (row[0], row[1]): _normalize_type(row[2]) for row in rows
            }
            for (table, column), expected_type in expected_columns.items():
                actual_type = actual_columns.get((table, column))
                if actual_type is None:
                    errors.append(f"missing column {table}.{column}")
                elif actual_type != expected_type:
                    errors.append(
                        f"{table}.{column} is {actual_type!r}, "
                        f"expected {expected_type!r}"
                    )
    except Exception as exc:  # noqa: BLE001 - the CLI must print a clear failure
        print(f"FAIL: cannot inspect database: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()

    if errors:
        print("FAIL: schema check found problems:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(
        f"OK: {len(expected_tables)} tables, "
        f"{len(expected_columns)} columns, {len(EXPECTED_EXTENSIONS)} extensions, "
        f"{len(EXPECTED_VECTOR_DIMS)} vector columns"
    )
    return 0


def _check_backend_shapes() -> list[str]:
    # M3 seam: resolve the configured backends and compare ONNX output shapes
    # to ``model.dim`` and the Vector columns. Never imported by --schema-only.
    return []


def run(*, schema_only: bool = False) -> int:
    if schema_only:
        return check_schema()

    errors = validate_registries()
    if errors:
        print("FAIL: registry check found problems:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    backend_errors = _check_backend_shapes()
    if backend_errors:
        print("FAIL: backend check found problems:", file=sys.stderr)
        for error in backend_errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(
        f"OK: {len(MODEL_REGISTRY)} models, "
        f"{len(REPOSITORY_REGISTRY)} repositories"
    )
    return check_schema()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.checks")
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="check the database schema without loading detection backends",
    )
    args = parser.parse_args(argv)
    return run(schema_only=args.schema_only)


if __name__ == "__main__":
    sys.exit(main())
