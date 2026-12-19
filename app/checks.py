"""Startup and CI schema/registry checks.

``--schema-only`` inspects the live database through a synchronous engine (the
migration URL if set) and never imports a detection or embedding backend. The
full check validates the model/repository registries, resolves the configured
backend names and exposes the embedder-dimension helper M3c uses after creating
an embedder.

Usage::

    python -m app.checks --schema-only
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path

from sqlalchemy import CheckConstraint, MetaData, text
from sqlalchemy.pool import NullPool

from app.core.registry import Registry, UnknownRegistration
from app.db.base import Base
from app.db.engine import create_sync_engine
from app.models.registry import MODEL_REGISTRY
from app.repositories.registry import REPOSITORY_REGISTRY

EXPECTED_EXTENSIONS = ("vector", "pg_trgm", "citext")

_FALLBACK_TYPE_NAMES = {
    "varchar": "character varying",
    "timestamptz": "timestamp with time zone",
}


def _model_module_names() -> list[str]:
    """Every ``app/models/*.py`` module except the package and the registry."""
    import app.models as models_pkg

    root = Path(models_pkg.__file__).resolve().parent
    return [
        f"{models_pkg.__name__}.{path.stem}"
        for path in sorted(root.glob("*.py"))
        if path.name not in {"__init__.py", "registry.py"}
    ]


def _import_registrations() -> list[str]:
    # Import surfaces are part of the contract: an unimported module is an
    # unregistered module. Scan the directory so adding a file without wiring it
    # into ``app/models/__init__.py`` is visible here.
    errors: list[str] = []
    for module_name in _model_module_names():
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - report the offending module
            errors.append(f"cannot import model module {module_name}: {exc}")
    import app.models  # noqa: F401
    import app.repositories  # noqa: F401

    return errors


def validate_registries() -> list[str]:
    """Return a list of human-readable registry errors (empty means good)."""
    errors: list[str] = _import_registrations()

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
            errors.append(f"MODEL_REGISTRY[{name!r}] points at table {model.__tablename__!r}")
        if model not in REPOSITORY_REGISTRY:
            errors.append(f"model {name!r} has no registered repository")

    registered_repos = {model for model, _ in REPOSITORY_REGISTRY.items()}
    for model, repo in REPOSITORY_REGISTRY.items():
        if model not in registered_classes:
            errors.append(f"repository {repo.__name__} serves unregistered model {model.__name__}")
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
    return vector_errors + vocabulary_errors()


def _vector_dimensions() -> dict[tuple[str, str], int]:
    """Vector dimensions declared on the ORM ``Vector`` columns.

    The metadata is the source of truth; schema comparison then checks the live
    database against these derived dimensions.
    """
    from pgvector.sqlalchemy import Vector

    dimensions: dict[tuple[str, str], int] = {}
    for table in Base.metadata.sorted_tables:
        for column in table.columns:
            if isinstance(column.type, Vector):
                dimensions[(table.name, column.name)] = int(column.type.dim or 0)
    return dimensions


def _validate_vector_columns() -> list[str]:
    errors: list[str] = []
    for (table, column), dimension in _vector_dimensions().items():
        if dimension <= 0:
            errors.append(f"{table}.{column} has no vector dimension")
    return errors


#: Closed vocabulary in app.core.enums -> the ORM table and CHECK constraint it must mirror.
_VOCABULARY_CONSTRAINTS: dict[str, tuple[str, str]] = {
    "EpisodeStatus": ("episode", "ck_episode_status"),
    "SourceKind": ("source", "ck_source_kind"),
    "TurnOrigin": ("speaker_turn", "ck_speaker_turn_origin"),
    "LabelKind": ("label", "ck_label_kind"),
    "JobStatus": ("job", "ck_job_status"),
    "ModelKind": ("model", "ck_model_kind"),
}
_IN_LIST = re.compile(r"\bIN\s*\(([^)]*)\)", re.IGNORECASE)
_QUOTED_VALUE = re.compile(r"'([^']*)'")


def _enum_classes() -> dict[str, type[StrEnum]]:
    """Every StrEnum defined in app.core.enums (the imported base is excluded)."""
    from app.core import enums

    return {
        member.__name__: member
        for member in vars(enums).values()
        if isinstance(member, type)
        and issubclass(member, StrEnum)
        and member.__module__ == enums.__name__
    }


def _vocabulary_errors(
    metadata: MetaData,
    enum_classes: Mapping[str, type[StrEnum]],
    constraints: Mapping[str, tuple[str, str]],
) -> list[str]:
    """Compare each closed vocabulary with its named ORM CHECK constraint.

    The pure core: callers pass the metadata, the enum classes and the mapping
    so tests can exercise every failure mode without a database.
    """
    errors: list[str] = []
    for name in sorted(set(enum_classes) - set(constraints)):
        errors.append(f"enum {name} has no CHECK constraint mapping")
    for name in sorted(set(constraints) - set(enum_classes)):
        mapped_table, mapped_constraint = constraints[name]
        errors.append(
            f"CHECK constraint mapping {name} -> {mapped_table}.{mapped_constraint} names no enum"
        )
    for name in sorted(set(enum_classes) & set(constraints)):
        expected = sorted(member.value for member in enum_classes[name])
        table_name, constraint_name = constraints[name]
        table = metadata.tables.get(table_name)
        if table is None:
            errors.append(f"enum {name}: table {table_name!r} does not exist")
            continue
        check = next(
            (
                item
                for item in table.constraints
                if isinstance(item, CheckConstraint) and item.name == constraint_name
            ),
            None,
        )
        if check is None:
            errors.append(
                f"enum {name}: table {table_name!r} has no CHECK constraint {constraint_name!r}"
            )
            continue
        sqltext = str(check.sqltext)
        match = _IN_LIST.search(sqltext)
        if match is None:
            errors.append(
                f"enum {name}: {table_name}.{constraint_name} has no IN (...) list: {sqltext!r}"
            )
            continue
        actual = sorted(_QUOTED_VALUE.findall(match.group(1)))
        if actual != expected:
            errors.append(
                f"enum {name} values {expected} do not match "
                f"{table_name}.{constraint_name} values {actual}"
            )
    return errors


def vocabulary_errors(metadata: MetaData | None = None) -> list[str]:
    """Return enum/CHECK-constraint drift for Base.metadata (empty means good)."""
    import app.models  # noqa: F401  (populate Base.metadata)

    return _vocabulary_errors(
        metadata if metadata is not None else Base.metadata,
        _enum_classes(),
        _VOCABULARY_CONSTRAINTS,
    )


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
    vector_dimensions = _vector_dimensions()
    engine = create_sync_engine(_sync_url(), None, poolclass=NullPool)
    errors: list[str] = []
    try:
        with engine.connect() as connection:
            extensions = {
                row[0] for row in connection.execute(text("SELECT extname FROM pg_extension"))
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
            actual_columns = {(row[0], row[1]): _normalize_type(row[2]) for row in rows}
            for (table, column), expected_type in expected_columns.items():
                actual_type = actual_columns.get((table, column))
                if actual_type is None:
                    errors.append(f"missing column {table}.{column}")
                elif actual_type != expected_type:
                    errors.append(
                        f"{table}.{column} is {actual_type!r}, expected {expected_type!r}"
                    )
            for (table, column), dimension in vector_dimensions.items():
                actual_type = actual_columns.get((table, column))
                expected_type = f"vector({dimension})"
                if actual_type is not None and actual_type != expected_type:
                    errors.append(
                        f"{table}.{column} is {actual_type!r}, "
                        f"expected {expected_type!r} from the ORM Vector"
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
        f"{len(vector_dimensions)} vector columns"
    )
    return 0


_EMBEDDER_VECTOR_COLUMNS: dict[str, tuple[str, str]] = {
    "voice": ("voiceprint", "embedding"),
    "face": ("faceprint", "embedding"),
}


def expected_embedding_dimension(kind: str) -> int:
    """The ORM ``Vector`` dimension for ``kind`` (``voice`` or ``face``).

    M3c calls this after constructing an embedder and compares it to
    ``embedder.dimension`` with :func:`embedder_dimension_errors`; the ORM is the
    single source of truth for the column width (192 voice, 512 face).
    """

    try:
        table, column = _EMBEDDER_VECTOR_COLUMNS[kind]
    except KeyError:
        raise ValueError(
            f"unknown embedder kind {kind!r}; expected one of {sorted(_EMBEDDER_VECTOR_COLUMNS)}"
        ) from None
    dimension = _vector_dimensions().get((table, column))
    if dimension is None:
        raise ValueError(f"{table}.{column} is not a Vector column")
    return dimension


def embedder_dimension_errors(kind: str, dimension: int | None) -> list[str]:
    """Return a startup-style error when an embedder's width is wrong."""

    if dimension is None:
        return [f"{kind} embedder did not report a dimension"]
    try:
        expected = expected_embedding_dimension(kind)
    except ValueError as exc:
        return [str(exc)]
    if int(dimension) != expected:
        return [
            f"{kind} embedder reports dimension {int(dimension)}, "
            f"but the {kind} Vector column is {expected}"
        ]
    return []


def validate_backends() -> list[str]:
    """Resolve every configured backend name against its registry and catalog.

    A typo is a startup failure, not a first-request error. This never imports a
    heavy library or loads a model: importing a registry imports the backend
    modules, whose heavy imports are lazy. The provider catalogs are read (not
    merely built) to cross-check each configured spec's provenance (backend
    setting, embedding dimension, voice frontend) and its wrapped factory
    fail-closed. Embedder dimensions are verified by
    :func:`embedder_dimension_errors` when M3c constructs the embedder.
    """

    from app.config import settings

    try:
        from app.asr.base import TRANSCRIBERS
        from app.composition import (
            PROVIDER_BACKEND_SETTINGS,
            build_catalogs,
            provider_factory_class,
            provider_provenance_errors,
            validate_catalogs,
        )
        from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
        from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS
    except Exception as exc:  # noqa: BLE001 - startup must report, not crash
        return [f"cannot import backend registries: {type(exc).__name__}: {exc}"]

    # Label -> provider catalog name -> live registry. The Settings field per
    # catalog is single-sourced from composition.PROVIDER_BACKEND_SETTINGS.
    selections: list[tuple[str, str, Registry[str, type]]] = [
        ("face", "face-detectors", FACE_DETECTORS),
        ("diarizer", "diarizers", DIARIZERS),
        ("asd", "asd-backends", ASD_BACKENDS),
        ("voice", "voice-embedders", VOICE_EMBEDDERS),
        ("face-embed", "face-embedders", FACE_EMBEDDERS),
        # Importing app.asr.base already imported the app.asr package, which
        # registered both backends without loading faster-whisper.
        ("asr", "transcribers", TRANSCRIBERS),
    ]

    errors: list[str] = []
    configured: list[tuple[str, str, str, Registry[str, type]]] = []
    for label, catalog_name, registry in selections:
        field = PROVIDER_BACKEND_SETTINGS[catalog_name]
        key = getattr(settings, field)
        if key is None:
            continue
        configured.append((label, catalog_name, key, registry))
        try:
            registry.get(key)
        except UnknownRegistration as exc:
            errors.append(f"{label} backend: {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 - never hide a broken registry
            errors.append(f"{label} backend: {type(exc).__name__}: {exc}")

    # Plugin-catalog consultation (composition root): build the spec
    # catalogs from the live registries and enforce each configured spec's
    # provenance + wrapped factory fail-closed. One-way
    # catalog-subset-of-registry semantics (mirroring validate_catalogs): a
    # configured name absent from the catalog snapshot is NOT an error - the
    # catalog is a first-build-wins snapshot, so a backend registered after
    # the build (tests thaw-add fakes) still resolves through the live
    # registry check above. A typo still fails that registry check exactly
    # as before; a catalog build failure is reported, never raised.
    catalogs_built = False
    try:
        built = build_catalogs()
    except Exception as exc:  # noqa: BLE001 - startup must report, not crash
        errors.append(f"cannot build plugin catalogs: {type(exc).__name__}: {exc}")
    else:
        catalogs_built = True
        for label, catalog_name, key, registry in configured:
            spec = built[catalog_name].try_get(key)
            if spec is None:
                continue
            for error in provider_provenance_errors(catalog_name, spec):
                errors.append(f"{label} backend: {error}")
            live_factory = registry.try_get(key)
            if (
                live_factory is not None
                and provider_factory_class(spec.factory) is not live_factory
            ):
                errors.append(
                    f"{label} backend: catalog factory for {key!r} differs from the live registry"
                )

    if not errors:
        kinds = ["voice"] + (["face"] if settings.face_embed_backend else [])
        for kind in kinds:
            try:
                expected_embedding_dimension(kind)
            except ValueError as exc:
                errors.append(str(exc))

    # Wholesale catalog cross-check: every composed entry, not only the
    # configured-provider subset above. Appended after all historical
    # errors so their semantics and order are never masked or reordered.
    # The one-way snapshot semantics live inside validate_catalogs
    # (absent-from-snapshot is a skip, present-but-invalid is an error),
    # so a valid configuration still returns [] exactly as before. A
    # catalog build failure above already reported itself; validating
    # again would only repeat it, hence the built guard.
    if catalogs_built:
        try:
            errors.extend(validate_catalogs())
        except Exception as exc:  # noqa: BLE001 - startup must report, not crash
            errors.append(f"cannot validate plugin catalogs: {type(exc).__name__}: {exc}")
    return errors


def _backend_registries() -> dict[str, Registry[str, type]]:
    from app.asr.base import TRANSCRIBERS
    from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
    from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS

    return {
        "face detectors": FACE_DETECTORS,
        "diarizers": DIARIZERS,
        "asd backends": ASD_BACKENDS,
        "voice embedders": VOICE_EMBEDDERS,
        "face embedders": FACE_EMBEDDERS,
        "transcribers": TRANSCRIBERS,
    }


def freeze_registries() -> None:
    """Freeze model, repository, task and backend dispatch after validation.

    This is the single auditable freeze moment for the spec-carrying plugin
    catalogs too: app.composition.build_catalogs() derives them from the
    live registries (importing app.queue.tasks above already populated
    TASK_REGISTRY) immediately before they are frozen here. Reached by the
    API lifespan (app.main) and the worker on_startup (app.queue.settings),
    which both call this function.
    """

    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)
    from app.queue.registry import TASK_REGISTRY

    MODEL_REGISTRY.freeze()
    REPOSITORY_REGISTRY.freeze()
    TASK_REGISTRY.freeze()
    for registry in _backend_registries().values():
        registry.freeze()
    from app.composition import freeze_catalogs

    freeze_catalogs()


def validate_tasks() -> list[str]:
    """Every registered task must be async, on a configured queue and retryable."""

    import inspect

    from app.config import settings
    from app.queue.registry import TASK_REGISTRY

    errors: list[str] = []
    try:
        import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)
    except Exception as exc:  # noqa: BLE001 - report the offending module
        return [f"cannot import app.queue.tasks: {exc}"]

    allowed_queues = settings.queue_name_set
    for kind, spec in TASK_REGISTRY.items():
        if not kind or not isinstance(kind, str):
            errors.append(f"task registry has an invalid name {kind!r}")
        if spec.queue not in allowed_queues:
            errors.append(
                f"task {kind!r} uses queue {spec.queue!r}, not one of {sorted(allowed_queues)}"
            )
        if not inspect.iscoroutinefunction(spec.func):
            errors.append(f"task {kind!r} is not an async function")
        if spec.timeout_s <= 0:
            errors.append(f"task {kind!r} has a non-positive timeout")
        if spec.max_tries < 1:
            errors.append(f"task {kind!r} has max_tries < 1")
        if spec.keep_result_s < 0:
            errors.append(f"task {kind!r} has a negative keep_result")
    return errors


def run(*, schema_only: bool = False) -> int:
    if schema_only:
        return check_schema()

    errors = validate_registries()
    if errors:
        print("FAIL: registry check found problems:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    task_errors = validate_tasks()
    if task_errors:
        print("FAIL: task check found problems:", file=sys.stderr)
        for error in task_errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    backend_errors = validate_backends()
    if backend_errors:
        print("FAIL: backend check found problems:", file=sys.stderr)
        for error in backend_errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    from app.queue.registry import TASK_REGISTRY

    print(
        f"OK: {len(MODEL_REGISTRY)} models, "
        f"{len(REPOSITORY_REGISTRY)} repositories, "
        f"{len(TASK_REGISTRY)} tasks"
    )
    code = check_schema()
    if code == 0:
        # Freeze only after every check passed; --schema-only stays
        # non-mutating so it can run in a process that may still register.
        freeze_registries()
    return code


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
