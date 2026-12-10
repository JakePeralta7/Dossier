"""One-way cutover: copy a local data tree into the S3 bucket, per root.

DEPRECATED pending cutover: retained only until the operator confirms the
production cutover (docs/storage.md, "Cutover runbook"). The S3-only Compose
file no longer mounts the old data volumes, so the copy must run *before*
the code swap. Delete this tool in a follow-up change once production is
confirmed on the bucket; do not delete it earlier.

Generalizes ``tools/copy_resources_to_s3.py`` (which this tool reuses for
the verified per-object copy) to every migratable root::

    uv run python tools/copy_to_s3.py --root datasets
    uv run python tools/copy_to_s3.py --root models --src /data/models
    uv run python tools/copy_to_s3.py --root exports --check-config

Roots and bucket keys: ``resources`` keeps its historical prefix-free keys
(``<show>/<kind>/<sha256>/<file>``; the ``.staging`` scratch tree is
skipped), while ``datasets``/``models``/``runs`` mirror the local tree
under their same-named top-level prefix. The ``exports`` root instead
*transforms* each episode export pair (see ``_copy_export_pair``): a
byte-for-byte copy would strand every legacy export behind the s3
reader's generation-marker contract. Symlinks are never followed.
Verification is per object (re-read SHA-256), re-runs are idempotent
(verified objects are skipped), reporting is counts plus the relative
keys of failures - never a credential value, never an absolute host
path. Manual and gated like ``tools/fetch_models.py``: tests never
call it against a real endpoint, and it never runs implicitly.

Exit codes: 0 = every object verified, 1 = at least one object failed,
2 = configuration incomplete or source root missing.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import sys
import uuid
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import anyio

from app.config import Settings
from app.core.exceptions import StorageError
from app.storage import ObjectStore, create_s3_object_store, resolve_s3_config
from app.storage.base import CHUNK_SIZE

try:  # package import under pytest; sibling import as a plain script
    from tools.copy_resources_to_s3 import (
        CopyResult,
        ScanError,
        _local_digest,
        _stored_digest,
        copy_resources,
    )
except ModuleNotFoundError:  # pragma: no cover - script invocation
    from copy_resources_to_s3 import (  # type: ignore[no-redef]
        CopyResult,
        ScanError,
        _local_digest,
        _stored_digest,
        copy_resources,
    )

_ACCESS_VAR = "DOSSIER_S3_ACCESS_KEY_FILE"
_SECRET_VAR = "DOSSIER_S3_SECRET_KEY_FILE"

#: root name -> (bucket key prefix, Settings attribute, skip .staging tree)
ROOTS: dict[str, tuple[str, str, bool]] = {
    "resources": ("", "resources_dir", True),
    "datasets": ("datasets", "datasets_dir", False),
    "exports": ("exports", "exports_dir", False),
    "models": ("models", "models_dir", False),
    "runs": ("runs", "runs_dir", False),
}


@dataclass(frozen=True, slots=True)
class CutoverConfig:
    root: str
    src_dir: Path
    endpoint_url: str = ""
    bucket: str = ""
    region: str = "us-east-1"
    addressing_style: str = "path"
    access_key_file: Path | None = None
    secret_key_file: Path | None = None

    @property
    def key_prefix(self) -> str:
        return ROOTS[self.root][0]


def cutover_config_from_settings(current: Settings, root: str) -> CutoverConfig:
    _, attribute, _ = ROOTS[root]
    resolved = resolve_s3_config(current)
    return CutoverConfig(
        root=root,
        src_dir=Path(getattr(current, attribute)),
        endpoint_url=resolved.endpoint_url,
        bucket=resolved.bucket,
        region=resolved.region,
        addressing_style=resolved.addressing_style,
        access_key_file=resolved.access_key_file,
        secret_key_file=resolved.secret_key_file,
    )


def config_problems(config: CutoverConfig) -> list[str]:
    """Missing configuration or source tree; file contents never appear."""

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
    if not config.src_dir.is_dir():
        problems.append("source root does not exist")
    return problems


def tree_files(root: Path, *, skip_staging: bool = False) -> list[tuple[str, Path]]:
    """Every regular file under ``root`` as (relative POSIX path, path).

    Symlinks and junctions are never followed. With ``skip_staging`` the
    top-level ``.staging`` scratch tree is skipped (the resources rule).
    An unlistable subtree (or unclassifiable entry, other than one that
    vanished mid-scan) raises ``ScanError``: the scan gates the copy, so
    a partial tree can never exit 0 looking complete.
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
                    if skip_staging and path.relative_to(base).parts == (".staging",):
                        continue
                    stack.append(path)
                elif entry.is_file(follow_symlinks=False):
                    relative = path.relative_to(base).as_posix()
                    if skip_staging and relative.startswith(".staging/"):
                        continue
                    found.append((relative, path))
            except FileNotFoundError:
                continue  # vanished mid-scan: a benign race, not a skip
            except OSError:
                raise ScanError("source tree could not be read") from None
    return sorted(found)


def files_for_root(config: CutoverConfig) -> list[tuple[str, Path]]:
    """Local files mapped to their bucket keys for this root."""

    _, _, skip_staging = ROOTS[config.root]
    prefix = config.key_prefix
    files = tree_files(config.src_dir, skip_staging=skip_staging)
    if not prefix:
        return files
    return [(f"{prefix}/{relative}", path) for relative, path in files]


# --------------------------------------------------------------- exports pairs
#
# A local-mode export is a media/sidecar pair at the top-level key, but the
# s3 reader resolves only through a marker carrying a valid ``generation``
# with the media at ``generations/<gen>/<name>`` (the store publish shape).
# A byte-for-byte copy would therefore 404 every pre-existing export after
# the flip, so the exports root transforms each pair instead: media to its
# generation key first, sidecar+``generation`` marker last. Generation
# discovery makes re-runs idempotent - an existing bucket marker names the
# generation to verify against, so an already-transformed pair is skipped
# (or repaired in place), never double-transformed under a new generation.

_EXPORT_MEDIA_SUFFIXES = frozenset({".mp4", ".mov", ".m4v"})
_MARKER_READ_LIMIT = 16 * 1024 * 1024


@dataclass(slots=True)
class _ExportPair:
    episode: str
    revision: str
    name: str
    media_path: Path | None = None
    media_generation: str | None = None
    sidecar_path: Path | None = None

    @property
    def media_key(self) -> str:
        return f"exports/{self.episode}/{self.revision}/{self.name}"

    @property
    def marker_key(self) -> str:
        return f"exports/{self.episode}/{self.revision}/{self.name}.json"

    def generation_media_key(self, generation: str) -> str:
        return (
            f"exports/{self.episode}/{self.revision}"
            f"/generations/{generation}/{self.name}"
        )


def _is_generation_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 32
        and all(char in "0123456789abcdef" for char in value)
    )


def _is_episode_segment(value: str) -> bool:
    try:
        UUID(value)
    except ValueError:
        return False
    return True


def _partition_export_files(
    files: list[tuple[str, Path]],
) -> tuple[list[_ExportPair], list[tuple[str, Path]]]:
    """Split exports-tree files into episode pairs and verbatim leftovers."""

    pairs: dict[tuple[str, str, str], _ExportPair] = {}
    others: list[tuple[str, Path]] = []
    for relative, path in files:
        parts = relative.split("/")
        pair: _ExportPair | None = None
        is_sidecar = False
        generation: str | None = None
        name: str | None = None
        if (
            len(parts) == 3
            and _is_episode_segment(parts[0])
            and parts[1].isdigit()
        ):
            episode, revision, filename = parts
            if filename.endswith(".json") and len(filename) > len(".json"):
                name = filename[: -len(".json")]
                is_sidecar = True
            else:
                name = filename
        elif (
            len(parts) == 5
            and _is_episode_segment(parts[0])
            and parts[1].isdigit()
            and parts[2] == "generations"
            and _is_generation_id(parts[3])
        ):
            episode, revision, name = parts[0], parts[1], parts[4]
            generation = parts[3]
        else:
            others.append((relative, path))
            continue
        assert name is not None  # narrowed by the branches above
        if Path(name).suffix.lower() not in _EXPORT_MEDIA_SUFFIXES:
            others.append((relative, path))
            continue
        pair = pairs.setdefault(
            (episode, revision, name), _ExportPair(episode, revision, name)
        )
        if is_sidecar:
            pair.sidecar_path = path
        else:
            pair.media_path = path
            pair.media_generation = generation
    return [pairs[key] for key in sorted(pairs)], others


def _read_local_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _read_stream_bytes(stream: Any) -> bytes:
    chunks: list[bytes] = []
    remaining = _MARKER_READ_LIMIT
    while remaining > 0:
        chunk = stream.read(min(CHUNK_SIZE, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


async def _read_object_bytes(store: ObjectStore, key: str) -> bytes | None:
    """One small stored object, or None when missing/unreadable/oversized."""

    try:
        streamed = await store.get_stream(key)
    except Exception:  # noqa: BLE001 - an unreadable marker is just absent
        return None
    try:
        return await anyio.to_thread.run_sync(
            partial(_read_stream_bytes, streamed.stream)
        )
    except Exception:  # noqa: BLE001 - same treatment as a missing marker
        return None
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(streamed.stream.close)


def _merge_result(target: CopyResult, source: CopyResult) -> None:
    target.scanned += source.scanned
    target.copied += source.copied
    target.repaired += source.repaired
    target.skipped_verified += source.skipped_verified
    target.failed += source.failed
    target.bytes_copied += source.bytes_copied
    target.failures.extend(source.failures)


async def _copy_export_pair(store: ObjectStore, result: CopyResult, pair: _ExportPair) -> None:
    """Transform one legacy pair in the bucket (media first, marker last)."""

    if pair.media_path is None or pair.sidecar_path is None:
        # Count each present member as scanned and each missing member as
        # its own failure: an unpaired export can never be published.
        if pair.media_path is not None:
            result.scanned += 1
            result.record_failure(pair.media_key, "export pair incomplete")
        else:
            result.record_failure(pair.media_key, "export pair incomplete")
        if pair.sidecar_path is not None:
            result.scanned += 1
            result.record_failure(pair.marker_key, "export pair incomplete")
        else:
            result.record_failure(pair.marker_key, "export pair incomplete")
        return

    result.scanned += 2
    try:
        sidecar_raw = await anyio.to_thread.run_sync(
            partial(_read_local_bytes, pair.sidecar_path)
        )
        sidecar: Any = json.loads(sidecar_raw.decode("utf-8"))
        local_sha, size = await anyio.to_thread.run_sync(
            partial(_local_digest, pair.media_path)
        )
    except OSError:
        result.record_failure(pair.media_key, "local read failed")
        result.record_failure(pair.marker_key, "local read failed")
        return
    except ValueError:
        result.record_failure(pair.media_key, "export sidecar invalid")
        result.record_failure(pair.marker_key, "export sidecar invalid")
        return
    recorded_sha = sidecar.get("sha256") if isinstance(sidecar, dict) else None
    recorded_size = sidecar.get("size_bytes") if isinstance(sidecar, dict) else None
    if (
        not isinstance(sidecar, dict)
        or not isinstance(recorded_sha, str)
        or not recorded_sha
        or not isinstance(recorded_size, int)
        or isinstance(recorded_size, bool)
        or recorded_size < 0
        or (
            sidecar.get("generation") is not None
            and not _is_generation_id(sidecar.get("generation"))
        )
    ):
        result.record_failure(pair.media_key, "export sidecar invalid")
        result.record_failure(pair.marker_key, "export sidecar invalid")
        return
    if recorded_sha != local_sha or recorded_size != size:
        result.record_failure(pair.media_key, "sha256 mismatch")
        result.record_failure(pair.marker_key, "sha256 mismatch")
        return

    # Generation discovery: a local generation-shaped pair keeps its
    # generation; otherwise the bucket marker (from a previous run of this
    # tool, or a store-mode publish) names the generation to verify
    # against; only a pair with no usable marker gets a fresh generation.
    generation: str | None = None
    if (
        pair.media_generation is not None
        and sidecar.get("generation") == pair.media_generation
    ):
        generation = pair.media_generation
    else:
        existing_raw = await _read_object_bytes(store, pair.marker_key)
        if existing_raw is not None:
            try:
                existing: Any = json.loads(existing_raw.decode("utf-8"))
            except ValueError:
                existing = None
            if isinstance(existing, dict) and _is_generation_id(
                existing.get("generation")
            ):
                generation = str(existing["generation"])
    if generation is None:
        generation = uuid.uuid4().hex
    media_key = pair.generation_media_key(generation)

    media_result = await copy_resources(store, [(media_key, pair.media_path)])
    media_result.scanned = 0  # the pair accounting above already counted it
    _merge_result(result, media_result)
    if media_result.failed:
        result.record_failure(pair.marker_key, "export pair incomplete")
        return

    marker_bytes = (
        json.dumps(
            {**dict(sidecar), "generation": generation},
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    existing_raw = await _read_object_bytes(store, pair.marker_key)
    if existing_raw == marker_bytes:
        result.skipped_verified += 1
        return
    repairing = existing_raw is not None
    try:
        put = await store.put_stream(
            pair.marker_key, io.BytesIO(marker_bytes), size_hint=len(marker_bytes)
        )
        if put.sha256 != hashlib.sha256(marker_bytes).hexdigest() or put.key != pair.marker_key:
            result.record_failure(pair.marker_key, "sha256 mismatch")
            return
        streamed = await store.get_stream(pair.marker_key)
        if await _stored_digest(streamed.stream) != hashlib.sha256(marker_bytes).hexdigest():
            result.record_failure(pair.marker_key, "sha256 mismatch")
            return
    except StorageError:
        result.record_failure(pair.marker_key, "object storage operation failed")
        return
    except Exception:  # noqa: BLE001 - one bad marker never stops the copy
        result.record_failure(pair.marker_key, "stream read failed")
        return
    result.bytes_copied += len(marker_bytes)
    if repairing:
        result.repaired += 1
    else:
        result.copied += 1
    # A verbatim top-level media object from a pre-transform copy is dead
    # weight once the marker resolves elsewhere; remove it best-effort.
    if media_key != pair.media_key:
        with suppress(Exception):
            if await store.head(pair.media_key) is not None:
                await store.delete(pair.media_key)


async def _copy_exports_root(store: ObjectStore, config: CutoverConfig) -> CopyResult:
    files = await anyio.to_thread.run_sync(partial(tree_files, config.src_dir))
    pairs, others = _partition_export_files(files)
    result = CopyResult()
    for pair in pairs:
        await _copy_export_pair(store, result, pair)
    if others:
        verbatim = [
            (f"{config.key_prefix}/{relative}", path) for relative, path in others
        ]
        _merge_result(result, await copy_resources(store, verbatim))
    return result


async def copy_root(store: ObjectStore, config: CutoverConfig) -> CopyResult:
    """Copy (or verify-and-skip) the configured root's whole tree."""

    if config.root == "exports":
        return await _copy_exports_root(store, config)
    files = await anyio.to_thread.run_sync(partial(files_for_root, config))
    return await copy_resources(store, files)


async def _run(config: CutoverConfig) -> int:
    store = create_s3_object_store(
        endpoint_url=config.endpoint_url,
        bucket=config.bucket,
        region=config.region,
        addressing_style=config.addressing_style,
        access_key_file=config.access_key_file,
        secret_key_file=config.secret_key_file,
    )
    result = await copy_root(store, config)
    for key, reason in result.failures:
        print(f"failed: {key} ({reason})", file=sys.stderr)
    print(
        f"root={config.root} scanned={result.scanned} copied={result.copied} "
        f"repaired={result.repaired} skipped_verified={result.skipped_verified} "
        f"failed={result.failed} bytes_copied={result.bytes_copied}"
    )
    return 1 if result.failed else 0


def main(argv: list[str] | None = None, *, config: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/copy_to_s3.py")
    parser.add_argument(
        "--root",
        choices=sorted(ROOTS),
        default="resources",
        help="which local tree to copy (default: resources)",
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=None,
        help="local tree to copy (default: the root's DOSSIER_*_DIR setting)",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="only validate endpoint/bucket/credential-file/root presence; no network",
    )
    args = parser.parse_args(argv)
    cutover = cutover_config_from_settings(
        config if config is not None else Settings(), args.root
    )
    if args.src is not None:
        cutover = replace(cutover, src_dir=Path(args.src))
    problems = config_problems(cutover)
    if args.check_config:
        print(
            json.dumps(
                {
                    "ready": not problems,
                    "missing": problems,
                    "root": cutover.root,
                    "endpoint_present": bool(cutover.endpoint_url),
                    "bucket_present": bool(cutover.bucket),
                    "access_key_file_present": cutover.access_key_file is not None,
                    "secret_key_file_present": cutover.secret_key_file is not None,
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
        return asyncio.run(_run(cutover))
    except ScanError:
        # Fixed text: the scan failed, nothing was copied, never exit 0.
        print("copy failed: source tree could not be read", file=sys.stderr)
        return 1
    except StorageError as exc:
        print(f"copy failed: {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
