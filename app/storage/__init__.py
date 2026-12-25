"""Provider-agnostic object storage behind one async protocol.

Live re-read seam: every factory resolves its endpoint/bucket/region/addressing
style and stored credentials through :func:`resolve_s3_config` on every
construction, so persisted PostgreSQL settings changes (setup completion or the
settings API) are picked up without a process restart. Precedence per field is
explicit init kwargs on the ``Settings`` instance > persisted PostgreSQL
values applied to the live settings snapshot > defaults. Environment variables
for persisted S3 fields are never live configuration. Secret values are held
in SecretStr and never logged, returned by status endpoints or embedded in
error messages; no secret files are read at use time.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

import anyio
from pydantic import SecretStr

from app.core.exceptions import StorageError
from app.core.registry import Registry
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
from app.storage.s3 import S3ObjectStore

if TYPE_CHECKING:
    from app.config import Settings


#: The only first-party object-store adapter today; a selector setting may
#: point at another registered spec later without editing the storage roots.
DEFAULT_STORAGE_BACKEND = "s3"


@dataclass(frozen=True, slots=True)
class StorageBackendSpec:
    """Named selection spec for one ObjectStore adapter factory.

    Registered in :data:`STORAGE_BACKENDS` beside the ``ObjectStore`` protocol.
    Only the real S3 adapter is registered (no invented adapters); tests and
    future adapters can thaw-add a spec without touching root dispatch.
    """

    name: str
    label: str
    description: str
    builder: Callable[[Settings], ObjectStore]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("storage backend spec name must be non-empty")
        if not self.label:
            raise ValueError(f"storage backend {self.name!r} label must be non-empty")

    def build(self, config: Settings) -> ObjectStore:
        return self.builder(config)


STORAGE_BACKENDS: Registry[str, StorageBackendSpec] = Registry("storage backends")


def build_object_store(name: str, config: Settings) -> ObjectStore:
    """Build the named storage backend spec for ``config``."""

    return STORAGE_BACKENDS.get(name).build(config)


@dataclass(frozen=True)
class ResolvedS3Config:
    """Effective S3 settings for one factory call (see :func:`resolve_s3_config`)."""

    endpoint_url: str = ""
    bucket: str = ""
    region: str = "us-east-1"
    addressing_style: str = "path"
    access_key: SecretStr | None = field(default=None, repr=False)
    secret_key: SecretStr | None = field(default=None, repr=False)
    access_key_present: bool = False
    secret_key_present: bool = False
    secrets_error: str | None = None

    @property
    def configured(self) -> bool:
        """Endpoint + bucket present and both stored credentials usable."""

        return bool(
            self.endpoint_url.strip()
            and self.bucket.strip()
            and self.access_key_present
            and self.secret_key_present
            and self.access_key is not None
            and self.secret_key is not None
            and not self.secrets_error
        )


def resolve_s3_config(config: Settings) -> ResolvedS3Config:
    """Resolve effective S3 config from explicit init kwargs + PostgreSQL.

    The live persisted snapshot is applied to ``config`` by the request/task
    loader (or by a sync loader when a standalone process calls this directly).
    A missing/invalid ``DOSSIER_SETTINGS_KEY`` leaves stored secrets unreadable
    (fail closed, coded secret error) without leaking ciphertext or paths.
    """

    explicit: frozenset[str] = getattr(config, "_explicit_init_fields", frozenset())
    s3_fields = {
        "s3_endpoint_url",
        "s3_bucket",
        "s3_region",
        "s3_addressing_style",
        "s3_access_key",
        "s3_secret_key",
    }
    from app.core.settings_runtime import cache_is_initialized_for, resolve_stored_secret

    if not cache_is_initialized_for(config) and not s3_fields <= explicit:
        from app.core.settings_sync import refresh_runtime_settings_sync

        refresh_runtime_settings_sync(config)

    def pick(field: str, default: Any) -> Any:
        return getattr(config, field, default)

    endpoint_url = str(pick("s3_endpoint_url", "") or "").strip()
    bucket = str(pick("s3_bucket", "") or "").strip()
    region = str(pick("s3_region", "us-east-1") or "").strip() or "us-east-1"
    addressing_style = str(pick("s3_addressing_style", "path") or "").strip().lower() or "path"

    def resolve_secret(field: str) -> tuple[SecretStr | None, bool, str | None]:
        state = resolve_stored_secret(config, field, explicit=explicit)
        return (SecretStr(state.value) if state.value else None, state.present, state.error)

    access_key, access_present, access_error = resolve_secret("s3_access_key")
    secret_key, secret_present, secret_error = resolve_secret("s3_secret_key")
    errors = [code for code in (access_error, secret_error) if code]
    return ResolvedS3Config(
        endpoint_url=endpoint_url,
        bucket=bucket,
        region=region,
        addressing_style=addressing_style,
        access_key=access_key,
        secret_key=secret_key,
        access_key_present=access_present,
        secret_key_present=secret_present,
        secrets_error=errors[0] if errors else None,
    )


def create_s3_object_store(
    *,
    endpoint_url: str,
    bucket: str,
    region: str = "us-east-1",
    addressing_style: str = "path",
    access_key: str | None,
    secret_key: str | None,
) -> S3ObjectStore:
    """Build the S3 adapter from resolved in-memory credentials (fail closed)."""

    endpoint = endpoint_url.strip()
    if not endpoint:
        raise StorageError("DOSSIER_S3_ENDPOINT_URL is not configured")
    resolved_bucket = bucket.strip()
    if not resolved_bucket:
        raise StorageError("DOSSIER_S3_BUCKET is not configured")
    if not access_key:
        raise StorageError("S3 access key is not configured")
    if not secret_key:
        raise StorageError("S3 secret key is not configured")
    return S3ObjectStore.from_config(
        endpoint_url=endpoint,
        bucket=resolved_bucket,
        region=region.strip() or "us-east-1",
        addressing_style=addressing_style,
        access_key=access_key,
        secret_key=secret_key,
    )


def _build_s3_store(config: Settings) -> ObjectStore:
    """The one bucket adapter for ``config`` via the live resolver (S3-only)."""

    resolved = resolve_s3_config(config)
    if resolved.secrets_error:
        if resolved.secrets_error == "settings_key_missing":
            raise StorageError("DOSSIER_SETTINGS_KEY is not configured")
        if resolved.secrets_error == "settings_key_invalid":
            raise StorageError("DOSSIER_SETTINGS_KEY is invalid")
        raise StorageError("stored S3 credentials cannot be decrypted")
    return create_s3_object_store(
        endpoint_url=resolved.endpoint_url,
        bucket=resolved.bucket,
        region=resolved.region,
        addressing_style=resolved.addressing_style,
        access_key=(
            resolved.access_key.get_secret_value() if resolved.access_key is not None else None
        ),
        secret_key=(
            resolved.secret_key.get_secret_value() if resolved.secret_key is not None else None
        ),
    )


STORAGE_BACKENDS.add(
    DEFAULT_STORAGE_BACKEND,
    StorageBackendSpec(
        name=DEFAULT_STORAGE_BACKEND,
        label="S3-compatible object storage",
        description="Shared S3 bucket adapter resolved from PostgreSQL settings.",
        builder=_build_s3_store,
    ),
)


def _s3_store(config: Settings) -> ObjectStore:
    """Construct through the named storage backend selection spec."""

    return build_object_store(DEFAULT_STORAGE_BACKEND, config)


def object_store_for_resources(config: Settings) -> ObjectStore:
    """The resources root's S3 adapter (the shared bucket)."""

    return _s3_store(config)


def resources_store(config: Settings, *, injected: ObjectStore | None = None) -> ObjectStore:
    """The resources store a service writes through: injected wins, else S3."""

    if injected is not None:
        return injected
    return object_store_for_resources(config)


def object_store_for_datasets(config: Settings) -> ObjectStore:
    """The datasets root's S3 adapter (the shared bucket)."""

    return _s3_store(config)


def datasets_store(config: Settings, *, injected: ObjectStore | None = None) -> ObjectStore:
    """The datasets store: an injected store wins, else the live S3 adapter.

    Unconfigured (setup incomplete) raises a secret-free ``StorageError``
    at use time; importing/booting in setup mode stays clean.
    """

    if injected is not None:
        return injected
    return object_store_for_datasets(config)


def object_store_for_exports(config: Settings) -> ObjectStore:
    """The exports root's S3 adapter (the shared bucket)."""

    return _s3_store(config)


def exports_store(config: Settings, *, injected: ObjectStore | None = None) -> ObjectStore:
    """The exports store: an injected store wins, else the live S3 adapter."""

    if injected is not None:
        return injected
    return object_store_for_exports(config)


def object_store_for_models(config: Settings) -> ObjectStore:
    """The models root's S3 adapter (the shared bucket)."""

    return _s3_store(config)


def models_store(config: Settings, *, injected: ObjectStore | None = None) -> ObjectStore:
    """The models store: an injected store wins, else the live S3 adapter."""

    if injected is not None:
        return injected
    return object_store_for_models(config)


def object_store_for_runs(config: Settings) -> ObjectStore:
    """The runs root's S3 adapter (the shared bucket)."""

    return _s3_store(config)


def runs_store(config: Settings, *, injected: ObjectStore | None = None) -> ObjectStore:
    """The runs store: an injected store wins, else the live S3 adapter."""

    if injected is not None:
        return injected
    return object_store_for_runs(config)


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
    "DEFAULT_STORAGE_BACKEND",
    "MultipartUploadEntry",
    "ObjectEntry",
    "ObjectHead",
    "ObjectStore",
    "PutResult",
    "ResolvedS3Config",
    "S3ObjectStore",
    "STORAGE_BACKENDS",
    "StorageBackendSpec",
    "StorageCapabilities",
    "StreamedObject",
    "WorkingSetCache",
    "build_object_store",
    "create_s3_object_store",
    "datasets_store",
    "exports_store",
    "models_store",
    "object_store_for_datasets",
    "object_store_for_exports",
    "object_store_for_models",
    "object_store_for_resources",
    "object_store_for_runs",
    "put_stream_file",
    "resolve_s3_config",
    "resources_store",
    "runs_store",
    "validate_object_key",
]
