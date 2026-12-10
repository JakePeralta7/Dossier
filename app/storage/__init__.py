"""Provider-agnostic object storage behind one async protocol.

Live re-read seam (Task 4 boundary): the ``s3`` branch of
:func:`create_object_store` resolves its endpoint/bucket/region/addressing
style and key-file paths through :func:`resolve_s3_config` on *every*
construction, so a wizard write to ``<config_dir>/settings.json`` is picked
up without a process restart. Precedence per field is init kwargs (on the
``Settings`` instance) > live environment > live persisted file > the
instance's as-constructed value. Already-imported singletons for bootstrap
fields (database, queue, dirs) are unaffected by design, and no other
``settings.*`` call site is re-resolved - only these factories and the
worker model-materialization seam consult the live resolver.
"""

from __future__ import annotations

import os
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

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


_S3_ENV_VARS = {
    "s3_endpoint_url": "DOSSIER_S3_ENDPOINT_URL",
    "s3_bucket": "DOSSIER_S3_BUCKET",
    "s3_region": "DOSSIER_S3_REGION",
    "s3_addressing_style": "DOSSIER_S3_ADDRESSING_STYLE",
    "s3_access_key_file": "DOSSIER_S3_ACCESS_KEY_FILE",
    "s3_secret_key_file": "DOSSIER_S3_SECRET_KEY_FILE",
}


@dataclass(frozen=True)
class ResolvedS3Config:
    """Effective S3 settings for one factory call (see :func:`resolve_s3_config`)."""

    endpoint_url: str = ""
    bucket: str = ""
    region: str = "us-east-1"
    addressing_style: str = "path"
    access_key_file: Path | None = None
    secret_key_file: Path | None = None

    @property
    def configured(self) -> bool:
        """Endpoint + bucket present and both key files named (contents unchecked)."""

        return bool(
            self.endpoint_url.strip()
            and self.bucket.strip()
            and self.access_key_file is not None
            and self.secret_key_file is not None
        )


def _path_or_none(value: Any) -> Path | None:
    if value is None:
        return None
    text = str(value)
    return Path(text) if text else None


def resolve_s3_config(config: Settings) -> ResolvedS3Config:
    """Resolve the effective S3 config for ``config`` at use time (live seam).

    Per field: explicit init kwargs on the instance win, then the live
    process environment, then the live persisted file (mtime-checked via
    ``app.config.live_persisted_settings``), then the instance's
    as-constructed value. A malformed persisted file raises its fail-closed
    ``ValueError`` naming the file instead of silently resolving stale data.
    """

    from app.config import live_persisted_settings

    explicit: frozenset[str] = getattr(config, "_explicit_init_fields", frozenset())
    config_dir_value = getattr(config, "config_dir", None) or os.environ.get(
        "DOSSIER_CONFIG_DIR"
    )
    parsed = live_persisted_settings(config_dir_value) if config_dir_value else None
    persisted: dict[str, Any] = parsed.values if parsed is not None else {}

    def pick(field: str, default: Any) -> Any:
        if field in explicit:
            return getattr(config, field, default)
        env_var = _S3_ENV_VARS[field]
        if env_var in os.environ:
            return os.environ[env_var]
        if field in persisted:
            return persisted[field]
        return getattr(config, field, default)

    return ResolvedS3Config(
        endpoint_url=str(pick("s3_endpoint_url", "") or "").strip(),
        bucket=str(pick("s3_bucket", "") or "").strip(),
        region=str(pick("s3_region", "us-east-1") or "").strip() or "us-east-1",
        addressing_style=(
            str(pick("s3_addressing_style", "path") or "").strip().lower() or "path"
        ),
        access_key_file=_path_or_none(pick("s3_access_key_file", None)),
        secret_key_file=_path_or_none(pick("s3_secret_key_file", None)),
    )


def create_s3_object_store(
    *,
    endpoint_url: str,
    bucket: str,
    region: str = "us-east-1",
    addressing_style: str = "path",
    access_key_file: Path | None,
    secret_key_file: Path | None,
) -> S3ObjectStore:
    """Build the S3 adapter, reading the single shared key from its files.

    Fail-closed at use time: an absent endpoint or bucket raises a
    ``StorageError`` naming the setting (setup-mode imports stay clean;
    the factory is the authority once a caller actually wants the bucket).
    """

    endpoint = endpoint_url.strip()
    if not endpoint:
        raise StorageError("DOSSIER_S3_ENDPOINT_URL is not configured")
    bucket = bucket.strip()
    if not bucket:
        raise StorageError("DOSSIER_S3_BUCKET is not configured")
    return S3ObjectStore.from_config(
        endpoint_url=endpoint,
        bucket=bucket,
        region=region.strip() or "us-east-1",
        addressing_style=addressing_style,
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
        resolved = resolve_s3_config(config)
        return create_s3_object_store(
            endpoint_url=resolved.endpoint_url,
            bucket=resolved.bucket,
            region=resolved.region,
            addressing_style=resolved.addressing_style,
            access_key_file=resolved.access_key_file,
            secret_key_file=resolved.secret_key_file,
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
    "ResolvedS3Config",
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
    "resolve_s3_config",
    "resources_store_or_none",
    "runs_store_or_none",
    "validate_object_key",
]
