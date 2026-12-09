"""Immutable artifact lineage for registered models.

Every model row stores the lineage of the artifact it points at inside
``model.metrics`` (JSONB, so no migration is needed). The keys are always
present, even when a value is unavailable, so consumers can rely on the shape:

=====================  =======================================================
key                    value
=====================  =======================================================
sha256                 hex digest of the artifact bytes (``""`` without one)
git_commit             ``HEAD`` of the checkout, or ``"unknown"``
dataset_manifest_hash  sha256 over the sorted manifest files (``""`` if none)
seed                   training seed, or ``None``
config                 the full training configuration as JSON
opset                  ONNX opset for exported graphs, or ``None``
created_at             UTC ISO-8601 timestamp of registration
=====================  =======================================================

Registration is immutable: the same ``(kind, name, version)`` may only be
registered again with identical artifact bytes, in which case the existing row
is returned and its metrics are left untouched. Different bytes raise
:class:`RegistrationConflict`; bump the version instead.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

UNKNOWN_COMMIT = "unknown"
LINEAGE_KEYS = (
    "sha256",
    "git_commit",
    "dataset_manifest_hash",
    "seed",
    "config",
    "opset",
    "created_at",
)


class RegistrationConflict(RuntimeError):
    """A ``(kind, name, version)`` identity already holds a different artifact."""


def file_sha256(path: Path | str) -> str:
    """Hex sha256 of a file, read in blocks so large artifacts stay cheap."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit(start: Path | str | None = None) -> str:
    """The current commit, or ``"unknown"`` outside a checkout/no git binary."""

    root = Path(start) if start is not None else Path.cwd()
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_COMMIT
    value = completed.stdout.strip()
    if completed.returncode != 0 or not value:
        return UNKNOWN_COMMIT
    return value


def dataset_manifest_hash(paths: Iterable[Path | str] = ()) -> str:
    """Deterministic digest over the named manifest files.

    File names and contents are hashed in sorted path order, so reordering the
    input does not change the digest. ``""`` when no manifest is supplied.
    """

    ordered = sorted(Path(path) for path in paths)
    if not ordered:
        return ""
    digest = hashlib.sha256()
    for path in ordered:
        name = path.name.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        if path.is_file():
            digest.update(file_sha256(path).encode("ascii"))
        else:
            digest.update(b"missing")
    return digest.hexdigest()


def created_at() -> str:
    """UTC registration time as a second-resolution ISO-8601 string."""

    return datetime.now(UTC).isoformat(timespec="seconds")


def artifact_lineage(
    artifact: Path | str | None,
    *,
    config: Mapping[str, Any] | None = None,
    seed: int | None = None,
    dataset_manifest: Iterable[Path | str] = (),
    opset: int | None = None,
    commit: str | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """The lineage payload for one artifact, with every key present."""

    return {
        "sha256": "" if artifact is None else file_sha256(artifact),
        "git_commit": git_commit() if commit is None else commit,
        "dataset_manifest_hash": dataset_manifest_hash(dataset_manifest),
        "seed": seed,
        "config": dict(config or {}),
        "opset": opset,
        "created_at": created_at() if timestamp is None else timestamp,
    }


def database_dsn(url: str | None = None, default: str = "") -> str:
    """Strip the SQLAlchemy driver suffix for a psycopg connection."""

    import os

    value = url or os.environ.get("DOSSIER_DATABASE_URL", default)
    for prefix in ("postgresql+psycopg://", "postgresql+asyncpg://"):
        if value.startswith(prefix):
            return "postgresql://" + value[len(prefix) :]
    return value


def _connect(dsn: str) -> Any:
    """One indirection so tests can inject a racing connection."""

    import psycopg

    return psycopg.connect(dsn)


def register_model_row(
    artifact: Path | str,
    *,
    kind: str,
    name: str,
    version: str,
    metrics: Mapping[str, Any] | None = None,
    lineage: Mapping[str, Any] | None = None,
    database_url: str | None = None,
    default_database_url: str = "",
) -> UUID:
    """Insert the model row once and never overwrite its stored metrics.

    An existing row is returned unchanged when its stored ``sha256`` matches
    the artifact; a row with different bytes raises
    :class:`RegistrationConflict`. A row with empty metrics (created by the API
    for a queued run) is filled in once. A concurrent insert that wins the
    unique constraint is re-read and resolved by the same rule.
    """

    import psycopg
    from psycopg.types.json import Jsonb

    source = Path(artifact).resolve()
    if not source.is_file():
        raise RegistrationConflict(f"cannot register a missing artifact: {source}")
    if not name or not version:
        raise RegistrationConflict("a model row needs a non-empty name and version")
    payload = {
        **artifact_lineage(source),
        **dict(lineage or {}),
        **dict(metrics or {}),
    }
    # The artifact on disk is the authority for its own digest.
    payload["sha256"] = file_sha256(source)
    payload.setdefault("artifact", source.name)
    dsn = database_dsn(database_url, default_database_url)
    if not dsn:
        raise RegistrationConflict("a database URL is required to register a model")

    with _connect(dsn) as conn, conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT id, metrics
              FROM model
             WHERE kind = %s AND name = %s AND version = %s
             FOR UPDATE
            """,
            (kind, name, version),
        )
        row = cursor.fetchone()
        if row is None:
            try:
                # A savepoint keeps the outer transaction usable if a concurrent
                # registration wins the unique constraint between our SELECT and
                # this INSERT.
                with conn.transaction():
                    cursor.execute(
                        """
                        INSERT INTO model (kind, name, version, path, metrics)
                        VALUES (%s, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (kind, name, version, str(source), Jsonb(payload)),
                    )
                    inserted = cursor.fetchone()
            except psycopg.errors.UniqueViolation:
                cursor.execute(
                    """
                    SELECT id, metrics
                      FROM model
                     WHERE kind = %s AND name = %s AND version = %s
                    """,
                    (kind, name, version),
                )
                row = cursor.fetchone()
                if row is None:  # pragma: no cover - the winner is committed
                    raise RegistrationConflict(
                        f"{kind}/{name}/{version} was registered concurrently"
                    ) from None
            else:
                if inserted is None:  # pragma: no cover - RETURNING always yields
                    raise RegistrationConflict("the model row was not written")
                return UUID(str(inserted[0]))

        existing_id, existing_metrics = row
        existing = dict(existing_metrics or {})
        if existing.get("sha256") == payload["sha256"]:
            return UUID(str(existing_id))
        if existing:
            raise RegistrationConflict(
                f"{kind}/{name}/{version} is already registered for artifact "
                f"sha256 {existing.get('sha256')!r}; the new artifact has "
                f"{payload['sha256']!r}. Bump the version instead of overwriting."
            )
        cursor.execute(
            "UPDATE model SET path = %s, metrics = %s WHERE id = %s",
            (str(source), Jsonb(payload), existing_id),
        )
        return UUID(str(existing_id))


__all__ = [
    "LINEAGE_KEYS",
    "UNKNOWN_COMMIT",
    "RegistrationConflict",
    "artifact_lineage",
    "created_at",
    "database_dsn",
    "dataset_manifest_hash",
    "file_sha256",
    "git_commit",
    "register_model_row",
]
