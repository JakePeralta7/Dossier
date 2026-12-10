"""Import reference-episode masters into the S3 bucket, per file.

Reference episodes keep their masters on read-only media roots. This
operator tool copies each ``source.root != ""`` master from its media
root (never written to) to the managed bucket key under the episode
workspace, verifies HEAD size + SHA-256, and flips the row to managed -
the conversion :mod:`app.services.reference_import` implements.
Re-runs are idempotent (verified objects are skipped, only the flip
remains), a mismatch or missing file fails that file closed and leaves
its rows untouched, and reporting is counts plus the stored relative
path of each failure - never a credential value, never an absolute
host path. Manual and gated like ``tools/copy_to_s3.py``: tests never
call it against a real endpoint, and it never runs implicitly.

    uv run python tools/import_reference_masters.py --check-config
    uv run python tools/import_reference_masters.py --dry-run
    uv run python tools/import_reference_masters.py [--episode-id <uuid>]

Exit codes: 0 = every file converted or verified (or, with --dry-run,
every file planned), 1 = at least one file failed, 2 = configuration
incomplete.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import DomainError
from app.repositories.unit_of_work import UnitOfWork
from app.services.reference_import import (
    ReferenceImportResult,
    ReferenceImportService,
)
from app.storage import ObjectStore, create_s3_object_store, resolve_s3_config

_ACCESS_VAR = "DOSSIER_S3_ACCESS_KEY_FILE"
_SECRET_VAR = "DOSSIER_S3_SECRET_KEY_FILE"


@dataclass(frozen=True, slots=True)
class ImportConfig:
    endpoint_url: str = ""
    bucket: str = ""
    region: str = "us-east-1"
    addressing_style: str = "path"
    access_key_file: Path | None = None
    secret_key_file: Path | None = None
    database_url: str = ""
    datasets_dir: Path = Path("datasets")


def import_config_from_settings(current: Settings) -> ImportConfig:
    resolved = resolve_s3_config(current)
    return ImportConfig(
        endpoint_url=resolved.endpoint_url,
        bucket=resolved.bucket,
        region=resolved.region,
        addressing_style=resolved.addressing_style,
        access_key_file=resolved.access_key_file,
        secret_key_file=resolved.secret_key_file,
        database_url=current.database_url.strip(),
        datasets_dir=Path(current.datasets_dir),
    )


def config_problems(config: ImportConfig) -> list[str]:
    """Missing configuration by variable name; file contents never appear."""

    problems: list[str] = []
    if not config.endpoint_url:
        problems.append("DOSSIER_S3_ENDPOINT_URL")
    if not config.bucket:
        problems.append("DOSSIER_S3_BUCKET")
    for variable, path in (
        (_ACCESS_VAR, config.access_key_file),
        (_SECRET_VAR, config.secret_key_file),
    ):
        if path is None:
            problems.append(variable)
            continue
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError:
            problems.append(f"{variable} (cannot be read)")
            continue
        if not value:
            problems.append(f"{variable} (empty)")
    if not config.database_url:
        problems.append("DOSSIER_DATABASE_URL")
    return problems


async def _convert(
    config: ImportConfig,
    *,
    episode_id: UUID | None,
    dry_run: bool,
    store: ObjectStore | None,
    session_factory: Callable[[], AbstractAsyncContextManager[AsyncSession]] | None,
) -> ReferenceImportResult:
    resolved_store = store or create_s3_object_store(
        endpoint_url=config.endpoint_url,
        bucket=config.bucket,
        region=config.region,
        addressing_style=config.addressing_style,
        access_key_file=config.access_key_file,
        secret_key_file=config.secret_key_file,
    )
    if session_factory is None:
        from app.db.session import SessionFactory

        session_factory = SessionFactory
    async with session_factory() as session:
        service = ReferenceImportService(
            UnitOfWork(session),
            datasets_dir=config.datasets_dir,
            store=resolved_store,
        )
        if episode_id is not None:
            return await service.convert_episode(episode_id, dry_run=dry_run)
        return await service.convert_all(dry_run=dry_run)


def _print_result(result: ReferenceImportResult, *, dry_run: bool) -> None:
    for label, reason in result.failures:
        print(f"failed: {label} ({reason})", file=sys.stderr)
    print(
        f"episodes={result.episodes_scanned} episodes_flipped={result.episodes_flipped} "
        f"sources={result.sources_scanned} files={result.files_scanned} "
        f"copied={result.files_copied} skipped_verified={result.files_skipped_verified} "
        f"planned_copy={result.files_planned_copy} "
        f"planned_skip={result.files_planned_skip} "
        f"rows_flipped={result.rows_flipped} "
        f"bytes_copied={result.bytes_copied} failed={result.files_failed}"
        + (" dry_run=true" if dry_run else "")
    )


def main(
    argv: list[str] | None = None,
    *,
    config: Settings | None = None,
    store: ObjectStore | None = None,
    session_factory: Callable[
        [], AbstractAsyncContextManager[AsyncSession]
    ]
    | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="tools/import_reference_masters.py")
    parser.add_argument(
        "--episode-id",
        type=UUID,
        default=None,
        help="convert only this episode (default: every reference episode)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="plan only: no bucket writes and no row flips",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="only validate endpoint/bucket/credential-file/database presence; no network",
    )
    args = parser.parse_args(argv)
    import_config = import_config_from_settings(
        config if config is not None else Settings()
    )
    problems = config_problems(import_config)
    if args.check_config:
        print(
            json.dumps(
                {
                    "ready": not problems,
                    "missing": problems,
                    "endpoint_present": bool(import_config.endpoint_url),
                    "bucket_present": bool(import_config.bucket),
                    "access_key_file_present": import_config.access_key_file
                    is not None,
                    "secret_key_file_present": import_config.secret_key_file
                    is not None,
                    "database_present": bool(import_config.database_url),
                },
                indent=2,
            )
        )
        return 2 if problems else 0
    if problems:
        print(
            "missing configuration: " + ", ".join(problems),
            file=sys.stderr,
        )
        return 2
    try:
        result = asyncio.run(
            _convert(
                import_config,
                episode_id=args.episode_id,
                dry_run=args.dry_run,
                store=store,
                session_factory=session_factory,
            )
        )
    except DomainError as exc:
        # Fixed domain text only; never a credential or a host path.
        print(f"import failed: {exc.message}", file=sys.stderr)
        return 1
    _print_result(result, dry_run=args.dry_run)
    return 1 if result.files_failed else 0


if __name__ == "__main__":
    sys.exit(main())
