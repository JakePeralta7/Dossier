"""Provider-agnostic object storage behind one async protocol."""

from __future__ import annotations

from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, cast

import anyio

from app.core.exceptions import StorageError
from app.storage.base import (
    MultipartUploadEntry,
    ObjectEntry,
    ObjectHead,
    ObjectStore,
    PutResult,
    StorageCapabilities,
    StreamedObject,
    validate_object_key,
)
from app.storage.cache import CacheRequest, WorkingSetCache
from app.storage.local import LocalObjectStore
from app.storage.s3 import S3ObjectStore

if TYPE_CHECKING:
    from app.config import Settings


def read_credential_file(path: Path | None, variable: str) -> str:
    """Read one key file; errors name the setting, never the file's contents."""

    if path is None:
        raise StorageError(f"{variable} is not configured")
    try:
        value = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        raise StorageError(f"{variable} cannot be read") from None
    if not value:
        raise StorageError(f"{variable} is empty")
    return value


def create_s3_object_store(
    *,
    endpoint_url: str,
    bucket: str,
    region: str = "us-east-1",
    access_key_file: Path | None,
    secret_key_file: Path | None,
) -> S3ObjectStore:
    """Build the S3 adapter, reading the single shared key from its files."""

    return S3ObjectStore.from_config(
        endpoint_url=endpoint_url.strip(),
        bucket=bucket.strip(),
        region=region.strip() or "us-east-1",
        access_key=read_credential_file(access_key_file, "DOSSIER_S3_ACCESS_KEY_FILE"),
        secret_key=read_credential_file(secret_key_file, "DOSSIER_S3_SECRET_KEY_FILE"),
    )


def create_object_store(
    backend: str, *, local_root: Path, config: Settings
) -> ObjectStore:
    """The adapter for one storage root under its per-root backend switch."""

    if backend == "local":
        return LocalObjectStore(local_root)
    if backend == "s3":
        return create_s3_object_store(
            endpoint_url=config.s3_endpoint_url,
            bucket=config.s3_bucket,
            region=config.s3_region,
            access_key_file=config.s3_access_key_file,
            secret_key_file=config.s3_secret_key_file,
        )
    raise StorageError("unknown object storage backend")


def object_store_for_resources(config: Settings) -> ObjectStore:
    """The resources root's adapter under ``storage_backend_resources``."""

    return create_object_store(
        config.storage_backend_resources,
        local_root=config.resources_dir,
        config=config,
    )


def resources_store_or_none(
    config: Settings, *, injected: ObjectStore | None = None
) -> ObjectStore | None:
    """The resources twin of :func:`datasets_store_or_none` (None = local)."""

    if injected is not None:
        return injected
    if config.storage_backend_resources == "s3":
        return object_store_for_resources(config)
    return None


def object_store_for_datasets(config: Settings) -> ObjectStore:
    """The datasets root's adapter under ``storage_backend_datasets``."""

    return create_object_store(
        config.storage_backend_datasets,
        local_root=config.datasets_dir,
        config=config,
    )


def datasets_store_or_none(
    config: Settings, *, injected: ObjectStore | None = None
) -> ObjectStore | None:
    """The object store a datasets service writes through, or None for local.

    An injected store (tests, and callers that already built one) wins;
    otherwise ``storage_backend_datasets=s3`` builds the real adapter. ``None``
    is the local-filesystem mode: callers keep their established path-based
    publish semantics byte-identical.
    """

    if injected is not None:
        return injected
    if config.storage_backend_datasets == "s3":
        return object_store_for_datasets(config)
    return None


def object_store_for_exports(config: Settings) -> ObjectStore:
    """The exports root's adapter under ``storage_backend_exports``."""

    return create_object_store(
        config.storage_backend_exports,
        local_root=config.exports_dir,
        config=config,
    )


def exports_store_or_none(
    config: Settings, *, injected: ObjectStore | None = None
) -> ObjectStore | None:
    """The object store a deliverables service writes through, or None for local.

    The exports twin of :func:`datasets_store_or_none`: an injected store
    wins, otherwise ``storage_backend_exports=s3`` builds the real adapter,
    and ``None`` keeps the established local-filesystem publish semantics.
    """

    if injected is not None:
        return injected
    if config.storage_backend_exports == "s3":
        return object_store_for_exports(config)
    return None


def object_store_for_models(config: Settings) -> ObjectStore:
    """The models root's adapter under ``storage_backend_models``."""

    return create_object_store(
        config.storage_backend_models,
        local_root=config.models_dir,
        config=config,
    )


def models_store_or_none(
    config: Settings, *, injected: ObjectStore | None = None
) -> ObjectStore | None:
    """The per-artifact twin of :func:`datasets_store_or_none` (None = local).

    An injected store (tests, and callers that already built one) wins;
    otherwise ``storage_backend_models=s3`` builds the real adapter, and
    ``None`` keeps the established local ``models_dir`` files.
    """

    if injected is not None:
        return injected
    if config.storage_backend_models == "s3":
        return object_store_for_models(config)
    return None


def object_store_for_runs(config: Settings) -> ObjectStore:
    """The runs root's adapter under ``storage_backend_runs``."""

    return create_object_store(
        config.storage_backend_runs,
        local_root=config.runs_dir,
        config=config,
    )


def runs_store_or_none(
    config: Settings, *, injected: ObjectStore | None = None
) -> ObjectStore | None:
    """The runs twin of :func:`models_store_or_none` (None = local)."""

    if injected is not None:
        return injected
    if config.storage_backend_runs == "s3":
        return object_store_for_runs(config)
    return None


async def put_stream_file(store: ObjectStore, key: str, path: Path) -> PutResult:
    """PUT one local file's bytes to ``key`` (the handle closes shielded)."""

    size = await anyio.to_thread.run_sync(partial(Path.stat, path))
    handle = cast(
        BinaryIO,
        await anyio.to_thread.run_sync(partial(Path.open, path, "rb")),
    )
    try:
        return await store.put_stream(key, handle, size_hint=size.st_size)
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(handle.close)


__all__ = [
    "CacheRequest",
    "LocalObjectStore",
    "MultipartUploadEntry",
    "ObjectEntry",
    "ObjectHead",
    "ObjectStore",
    "PutResult",
    "S3ObjectStore",
    "StorageCapabilities",
    "StreamedObject",
    "WorkingSetCache",
    "create_object_store",
    "create_s3_object_store",
    "datasets_store_or_none",
    "exports_store_or_none",
    "models_store_or_none",
    "object_store_for_datasets",
    "object_store_for_exports",
    "object_store_for_models",
    "object_store_for_resources",
    "object_store_for_runs",
    "put_stream_file",
    "read_credential_file",
    "resources_store_or_none",
    "runs_store_or_none",
    "validate_object_key",
]
