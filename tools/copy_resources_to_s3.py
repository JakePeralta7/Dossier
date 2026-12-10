"""One-way cutover: copy a local resources tree into the S3 bucket.

Manual and gated like ``tools/fetch_models.py``: tests never call it, and it
never runs implicitly. Run it by hand on a machine that holds the key files:

    DOSSIER_S3_ENDPOINT_URL=https://<endpoint>:9000 DOSSIER_S3_BUCKET=<bucket> \
    DOSSIER_S3_ACCESS_KEY_FILE=/path/to/access-key.txt \
    DOSSIER_S3_SECRET_KEY_FILE=/path/to/secret-key.txt \
    uv run python tools/copy_resources_to_s3.py [--resources-dir /data/resources]
    uv run python tools/copy_resources_to_s3.py --check-config

Every local blob (the content-addressed `<show>/<kind>/<sha256>/<file>`
tree and `.thumbs/<sha>.jpg` previews; `.staging/` scratch is skipped,
symlinks are never followed) is PUT to the same bucket key. Verification is
per object: the stored bytes are re-read and their SHA-256 compared to the
local file's. Objects already present with matching bytes are verified and
skipped, so re-runs are idempotent; a mismatch is re-copied and re-verified.
Reporting is counts plus the relative keys of failures - never a credential
value and never an absolute host path.

Exit codes: 0 = every object verified in the bucket, 1 = at least one
object failed, 2 = configuration incomplete or source root missing
(variable names only). A missing source root is always an error exit -
an empty scan must never look like a successful copy.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import BinaryIO

import anyio

from app.config import Settings
from app.core.exceptions import StorageError
from app.storage import ObjectStore, create_s3_object_store, resolve_s3_config
from app.storage.base import CHUNK_SIZE

_ACCESS_VAR = "DOSSIER_S3_ACCESS_KEY_FILE"
_SECRET_VAR = "DOSSIER_S3_SECRET_KEY_FILE"


@dataclass(frozen=True, slots=True)
class CopyConfig:
    resources_dir: Path
    endpoint_url: str = ""
    bucket: str = ""
    region: str = "us-east-1"
    addressing_style: str = "path"
    access_key_file: Path | None = None
    secret_key_file: Path | None = None


@dataclass(slots=True)
class CopyResult:
    scanned: int = 0
    copied: int = 0
    repaired: int = 0
    skipped_verified: int = 0
    failed: int = 0
    bytes_copied: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)

    def record_failure(self, key: str, reason: str) -> None:
        self.failed += 1
        self.failures.append((key, reason))


def copy_config_from_settings(current: Settings) -> CopyConfig:
    resolved = resolve_s3_config(current)
    return CopyConfig(
        resources_dir=Path(current.resources_dir),
        endpoint_url=resolved.endpoint_url,
        bucket=resolved.bucket,
        region=resolved.region,
        addressing_style=resolved.addressing_style,
        access_key_file=resolved.access_key_file,
        secret_key_file=resolved.secret_key_file,
    )


def root_problems(config: CopyConfig) -> list[str]:
    """The source-root check: a missing tree must exit non-zero, never 0."""

    if not config.resources_dir.is_dir():
        return ["source root does not exist"]
    return []


def config_problems(config: CopyConfig) -> list[str]:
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
    return problems


class ScanError(OSError):
    """The source tree could not be fully scanned (fixed, path-free text)."""


def resource_files(root: Path) -> list[tuple[str, Path]]:
    """Every regular file under ``root`` as (relative POSIX key, path).

    The ``.staging`` scratch tree is skipped; symlinks and junctions are
    never followed, mirroring the local store's listing rules. A subtree
    that cannot be listed (or an entry that cannot be classified, other
    than one that vanished mid-scan) raises :class:`ScanError` - the
    scan is an all-or-nothing gate, so an unreadable tree exits non-zero
    instead of silently copying a partial tree as if complete.
    """

    base = Path(root)
    found: list[tuple[str, Path]] = []
    stack: list[Path] = [base]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            raise ScanError("source tree could not be read") from None
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if path.is_junction():
                        continue
                    relative_parts = path.relative_to(base).parts if path != base else ()
                    if relative_parts == (".staging",):
                        continue
                    stack.append(path)
                elif entry.is_file(follow_symlinks=False):
                    relative = path.relative_to(base).as_posix()
                    if relative.startswith(".staging/"):
                        continue
                    found.append((relative, path))
            except FileNotFoundError:
                continue  # vanished mid-scan: a benign race, not a skip
            except OSError:
                raise ScanError("source tree could not be read") from None
    return sorted(found)


def _local_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


async def _stored_digest(stream: BinaryIO) -> str:
    """SHA-256 of a stored object, read through its sync stream in a thread."""

    digest = hashlib.sha256()
    try:
        while True:
            chunk = await anyio.to_thread.run_sync(
                partial(stream.read, CHUNK_SIZE)
            )
            if not chunk:
                break
            digest.update(chunk)
    finally:
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(partial(_close_quietly, stream))
    return digest.hexdigest()


def _close_quietly(stream: object) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        # The stream is gone either way; closing must never mask the result.
        with suppress(Exception):
            close()


async def copy_resources(store: ObjectStore, files: list[tuple[str, Path]]) -> CopyResult:
    """Copy (or verify-and-skip) each file; one bad object never stops the rest."""

    result = CopyResult()
    for key, path in files:
        result.scanned += 1
        try:
            local_sha, size = await anyio.to_thread.run_sync(
                partial(_local_digest, path)
            )
        except OSError:
            result.record_failure(key, "local read failed")
            continue

        repairing = False
        try:
            head = await store.head(key)
            if head is not None and head.size_bytes == size:
                streamed = await store.get_stream(key)
                if await _stored_digest(streamed.stream) == local_sha:
                    result.skipped_verified += 1
                    continue
                repairing = True
            try:
                with path.open("rb") as handle:
                    put = await store.put_stream(key, handle, size_hint=size)
            except OSError:
                result.record_failure(key, "local read failed")
                continue
            if put.sha256 != local_sha or put.size_bytes != size or put.key != key:
                result.record_failure(key, "sha256 mismatch")
                continue
            streamed = await store.get_stream(key)
            if await _stored_digest(streamed.stream) != local_sha:
                result.record_failure(key, "sha256 mismatch")
                continue
        except StorageError:
            result.record_failure(key, "object storage operation failed")
            continue
        except Exception:  # noqa: BLE001 - a stream error fails this object only
            # Mid-stream read failures (local handle or stored stream) must
            # never abort the whole copy: count this object and move on.
            result.record_failure(key, "stream read failed")
            continue
        result.bytes_copied += size
        if repairing:
            result.repaired += 1
        else:
            result.copied += 1
    return result


async def _run(config: CopyConfig) -> int:
    store = create_s3_object_store(
        endpoint_url=config.endpoint_url,
        bucket=config.bucket,
        region=config.region,
        addressing_style=config.addressing_style,
        access_key_file=config.access_key_file,
        secret_key_file=config.secret_key_file,
    )
    files = await anyio.to_thread.run_sync(
        partial(resource_files, config.resources_dir)
    )
    result = await copy_resources(store, files)
    for key, reason in result.failures:
        print(f"failed: {key} ({reason})", file=sys.stderr)
    print(
        f"scanned={result.scanned} copied={result.copied} "
        f"repaired={result.repaired} skipped_verified={result.skipped_verified} "
        f"failed={result.failed} bytes_copied={result.bytes_copied}"
    )
    return 1 if result.failed else 0


def main(argv: list[str] | None = None, *, config: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/copy_resources_to_s3.py")
    parser.add_argument(
        "--resources-dir",
        type=Path,
        default=None,
        help="local resources tree to copy (default: DOSSIER_RESOURCES_DIR)",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="only validate endpoint/bucket/credential-file presence; no network",
    )
    args = parser.parse_args(argv)
    copy_config = copy_config_from_settings(config if config is not None else Settings())
    if args.resources_dir is not None:
        copy_config = replace(copy_config, resources_dir=Path(args.resources_dir))
    problems = config_problems(copy_config) + root_problems(copy_config)
    if args.check_config:
        print(
            json.dumps(
                {
                    "ready": not problems,
                    "missing": problems,
                    "endpoint_present": bool(copy_config.endpoint_url),
                    "bucket_present": bool(copy_config.bucket),
                    "access_key_file_present": copy_config.access_key_file is not None,
                    "secret_key_file_present": copy_config.secret_key_file is not None,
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
        return asyncio.run(_run(copy_config))
    except ScanError:
        # Fixed text: the scan failed, nothing was copied, never exit 0.
        print("copy failed: source tree could not be read", file=sys.stderr)
        return 1
    except StorageError as exc:
        # Fixed, secret-free domain message only.
        print(f"copy failed: {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
