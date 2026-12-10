"""Show resource catalog use cases.

The service owns the transaction boundaries and the ordering around them:
an upload is staged, validated and promoted outside the database transaction,
and only the row insert/update runs inside one. A failure after promotion
removes the promoted blob only when no row references its content.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
    PayloadTooLargeError,
    StorageError,
    StorageNotFoundError,
    UnsupportedMediaTypeError,
)
from app.media.resources import (
    RESOURCE_KINDS,
    VALIDATED_DETAIL_KEYS,
    InvalidResourceError,
    PromotedResource,
    ResourceTooLargeError,
    StagedResource,
    ThumbnailError,
    UnsupportedResourceError,
    ValidatedResource,
    discard_staging,
    promote_resource,
    resource_extension,
    stage_resource,
    validate_resource,
    write_store_resource_thumbnail,
)
from app.media.storage import UploadItem
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.repositories.resource import ResourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService, PageResult
from app.storage import resources_store
from app.storage.base import ObjectStore, validate_object_key

# Keys a caller may not use: they would smuggle a host path or biometric data
# into a row that the API later returns.
_FORBIDDEN_DETAIL_KEYS = frozenset(
    {
        "path",
        "paths",
        "file",
        "files",
        "filename",
        "dir",
        "directory",
        "storage",
        "storage_path",
        "local_path",
        "absolute_path",
        "embedding",
        "embeddings",
        "vector",
        "vectors",
        "biometric",
        "biometrics",
        "faceprint",
        "voiceprint",
    }
)


@dataclass(frozen=True, slots=True)
class ResourceFile:
    """A resolved resource blob for the file endpoint (bucket ``key``+``store``)."""

    path: Path | None
    mime: str
    filename: str
    sha256: str
    size_bytes: int
    archived: bool
    key: str | None = None
    store: ObjectStore | None = field(default=None, repr=False, compare=False)
    last_modified: datetime | None = None


@dataclass(frozen=True, slots=True)
class ResourceThumbnail:
    """A cached JPEG preview and the source hash it is keyed by."""

    path: Path | None
    sha256: str
    key: str | None = None
    size_bytes: int | None = None
    store: ObjectStore | None = field(default=None, repr=False, compare=False)
    last_modified: datetime | None = None


class ResourceService(BaseService):
    def __init__(
        self,
        uow: UnitOfWork,
        resources_dir: Path | None = None,
        *,
        store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._resources_dir = Path(
            settings.resources_dir if resources_dir is None else resources_dir
        )
        # Blobs live in the bucket; staging/validation stay on local scratch.
        self._store: ObjectStore = resources_store(settings, injected=store)

    async def list(
        self,
        show_id: UUID,
        *,
        kind: str | None = None,
        include_archived: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[ShowResource]:
        await self._uow.repository(Show).require(show_id)
        if kind is not None:
            _require_kind(kind)
        resources = self._uow.repo(ResourceRepository)
        return PageResult(
            items=await resources.list_for_show(
                show_id,
                kind=kind,
                include_archived=include_archived,
                limit=limit,
                offset=offset,
            ),
            total=await resources.count_for_show(
                show_id, kind=kind, include_archived=include_archived
            ),
        )

    async def create(
        self,
        show_id: UUID,
        *,
        kind: str,
        name: str,
        upload: UploadItem,
        details: dict[str, Any] | None = None,
    ) -> ShowResource:
        await self._uow.repository(Show).require(show_id)
        kind = _require_kind(kind)
        name = _validate_name(name)
        payload = _validate_details(details)

        resources = self._uow.repo(ResourceRepository)
        await self._check_quota(show_id)
        if await resources.find_active(show_id, kind, name) is not None:
            raise ConflictError(
                f"resource {name!r} already exists for this show and kind"
            )
        # Release the read transaction before the (possibly large) file work:
        # no pooled connection may stay pinned while the upload is staged.
        await self._uow.rollback_if_idle()

        staged, validated = await self._stage_and_validate(kind, upload, payload)
        promoted = await self._promote(show_id, kind, staged)
        try:
            async with self._uow.transaction():
                # Re-check under the write transaction: a concurrent request
                # may have taken the name or the last quota slot while the
                # file was staged. A failure leaves the promoted blob for the
                # future gc_resources sweep, never deletes a dedupe target.
                await self._check_quota(show_id)
                if await resources.find_active(show_id, kind, name) is not None:
                    raise ConflictError(
                        f"resource {name!r} already exists for this show and kind"
                    )
                row = await resources.add(
                    ShowResource(
                        show_id=show_id,
                        kind=kind,
                        name=name,
                        filename=staged.display_name,
                        mime=validated.mime,
                        size_bytes=staged.size_bytes,
                        sha256=staged.sha256,
                        storage_path=promoted.storage_path,
                        details=validated.details,
                    )
                )
        except IntegrityError as exc:
            raise ConflictError(
                f"resource {name!r} already exists for this show and kind"
            ) from exc
        finally:
            await discard_staging(staged)
        return row

    async def replace(
        self,
        show_id: UUID,
        resource_id: UUID,
        upload: UploadItem,
        details: dict[str, Any] | None = None,
    ) -> ShowResource:
        resources = self._uow.repo(ResourceRepository)
        old = await resources.require_in_show(show_id, resource_id)
        kind = old.kind
        name = old.name
        if details is None:
            # A file swap keeps the caller's earlier tags/licence/attribution;
            # the validator refreshes the facts it proves from the new file.
            payload = {
                key: value
                for key, value in old.details.items()
                if key not in VALIDATED_DETAIL_KEYS
            }
        else:
            payload = _validate_details(details)
        # Capture everything needed after a rollback (it expires instances),
        # then release the read transaction before the file work.
        await self._uow.rollback_if_idle()

        staged, validated = await self._stage_and_validate(kind, upload, payload)
        promoted = await self._promote(show_id, kind, staged)
        try:
            async with self._uow.transaction():
                # Re-read under the write transaction: the row may have been
                # archived or deleted while the upload was staged.
                current = await resources.require_in_show(show_id, resource_id)
                if current.archived_at is not None:
                    raise ConflictError(
                        f"resource {name!r} was archived by another request"
                    )
                # Archive first: the partial unique index allows one active
                # row per (show, kind, name), so the update must be flushed
                # before the replacement insert.
                await resources.set_archived(current, datetime.now(UTC))
                row = await resources.add(
                    ShowResource(
                        show_id=show_id,
                        kind=kind,
                        name=name,
                        filename=staged.display_name,
                        mime=validated.mime,
                        size_bytes=staged.size_bytes,
                        sha256=staged.sha256,
                        storage_path=promoted.storage_path,
                        details=validated.details,
                    )
                )
        except IntegrityError as exc:
            raise ConflictError(
                f"resource {name!r} already exists for this show and kind"
            ) from exc
        finally:
            await discard_staging(staged)
        return row

    async def update(
        self,
        show_id: UUID,
        resource_id: UUID,
        *,
        name: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> ShowResource:
        resources = self._uow.repo(ResourceRepository)
        resource = await resources.require_in_show(show_id, resource_id)

        new_name = resource.name if name is None else _validate_name(name)
        if name is not None and new_name != resource.name:
            existing = await resources.find_active(show_id, resource.kind, new_name)
            if existing is not None and existing.id != resource.id:
                raise ConflictError(
                    f"resource {new_name!r} already exists for this show and kind"
                )
        merged: dict[str, Any] | None = None
        if details is not None:
            payload = _validate_details(details)
            merged = {
                key: value
                for key, value in resource.details.items()
                if key in VALIDATED_DETAIL_KEYS
            }
            merged.update(payload)

        # Mutate only after every check passed: a rejected rename must not
        # leave a dirty row behind.
        resource.name = new_name
        if merged is not None:
            resource.details = merged
        try:
            async with self._uow.transaction():
                await resources.add(resource)
                # updated_at is a server-side onupdate: refresh it inside the
                # transaction so serialising the response never lazy-loads.
                await self._uow.session.refresh(resource)
        except IntegrityError as exc:
            raise ConflictError(
                f"resource {new_name!r} already exists for this show and kind"
            ) from exc
        return resource

    async def archive(self, show_id: UUID, resource_id: UUID) -> ShowResource:
        resources = self._uow.repo(ResourceRepository)
        resource = await resources.require_in_show(show_id, resource_id)
        if resource.archived_at is None:
            async with self._uow.transaction():
                await resources.set_archived(resource, datetime.now(UTC))
                await self._uow.session.refresh(resource)
        return resource

    async def restore(self, show_id: UUID, resource_id: UUID) -> ShowResource:
        resources = self._uow.repo(ResourceRepository)
        resource = await resources.require_in_show(show_id, resource_id)
        if resource.archived_at is None:
            return resource
        name = resource.name
        kind = resource.kind
        existing = await resources.find_active(show_id, kind, name)
        if existing is not None and existing.id != resource_id:
            raise ConflictError(
                f"resource {name!r} already exists for this show and kind"
            )
        await self._check_quota(show_id)
        await self._uow.rollback_if_idle()
        try:
            async with self._uow.transaction():
                # Re-read under the write transaction; a concurrent archive,
                # restore or rename must not be overwritten blindly.
                current = await resources.require_in_show(show_id, resource_id)
                if current.archived_at is not None:
                    active = await resources.find_active(show_id, kind, name)
                    if active is not None and active.id != resource_id:
                        raise ConflictError(
                            f"resource {name!r} already exists for this show "
                            "and kind"
                        )
                    await self._check_quota(show_id)
                    await resources.set_archived(current, None)
                    await self._uow.session.refresh(current)
        except IntegrityError as exc:
            raise ConflictError(
                f"resource {name!r} already exists for this show and kind"
            ) from exc
        return current

    async def resolve_file(
        self, show_id: UUID, resource_id: UUID
    ) -> ResourceFile:
        """The blob behind a resource; archived revisions still resolve."""

        resource = await self._uow.repo(ResourceRepository).require_in_show(
            show_id, resource_id
        )
        archived = resource.archived_at is not None
        return await self._resolve_store_file(resource, resource_id, archived)

    async def _resolve_store_file(
        self, resource: ShowResource, resource_id: UUID, archived: bool
    ) -> ResourceFile:
        key = resource.storage_path
        try:
            validate_object_key(key)
        except StorageError as exc:
            raise InvalidOperationError(
                "the stored resource path is invalid"
            ) from exc
        try:
            head = await self._store.head(key)
        except StorageNotFoundError:
            head = None
        if head is None:
            raise NotFoundError("resource file", resource_id)
        return ResourceFile(
            path=None,
            mime=resource.mime,
            filename=resource.filename,
            sha256=resource.sha256,
            size_bytes=head.size_bytes,
            archived=archived,
            key=key,
            store=self._store,
            last_modified=head.last_modified,
        )

    async def thumbnail(self, show_id: UUID, resource_id: UUID) -> ResourceThumbnail:
        """The cached JPEG preview of an image or video resource.

        Fonts and audio have no visual preview, so they are a 404 like a
        resource whose blob is gone; a file ffmpeg cannot decode is a 415.
        """

        resource = await self.resolve_file(show_id, resource_id)
        if not resource.mime.startswith(("image/", "video/")):
            raise NotFoundError("thumbnail", resource_id)
        # resolve_file opened a read transaction. Release it before the
        # (bounded but slow) ffmpeg run: no pooled connection may stay pinned
        # while a preview is built. ResourceFile is plain data, so no re-read
        # is needed.
        await self._uow.rollback_if_idle()
        if resource.key is None:
            raise InvalidOperationError("the stored resource path is invalid")
        try:
            stored = await write_store_resource_thumbnail(
                self._store,
                resource.key,
                resource.sha256,
                staging_dir=self._resources_dir,
            )
        except ThumbnailError as exc:
            raise UnsupportedMediaTypeError(str(exc)) from exc
        return ResourceThumbnail(
            path=None,
            sha256=resource.sha256,
            key=stored.key,
            size_bytes=stored.size_bytes,
            store=self._store,
            last_modified=stored.last_modified,
        )

    async def _check_quota(self, show_id: UUID) -> None:
        active = await self._uow.repo(ResourceRepository).count_active(show_id)
        if active >= settings.resources_max_per_show:
            raise ConflictError(
                f"this show already has {active} active resources "
                f"(limit {settings.resources_max_per_show})"
            )

    async def _stage_and_validate(
        self, kind: str, upload: UploadItem, details: dict[str, Any]
    ) -> tuple[StagedResource, ValidatedResource]:
        extension = resource_extension(upload.filename)
        try:
            staged = await stage_resource(
                self._resources_dir,
                upload,
                max_bytes=settings.resources_max_bytes,
            )
        except ResourceTooLargeError as exc:
            raise PayloadTooLargeError(str(exc)) from exc
        except InvalidResourceError as exc:
            raise InvalidOperationError(str(exc)) from exc
        try:
            validated = await validate_resource(kind, extension, staged, details)
        except UnsupportedResourceError as exc:
            await discard_staging(staged)
            raise UnsupportedMediaTypeError(str(exc)) from exc
        except BaseException:
            await discard_staging(staged)
            raise
        return staged, validated

    async def _promote(
        self, show_id: UUID, kind: str, staged: StagedResource
    ) -> PromotedResource:
        try:
            return await promote_resource(
                staged,
                show_id=show_id,
                kind=kind,
                store=self._store,
            )
        except BaseException:
            await discard_staging(staged)
            raise


def _require_kind(kind: str) -> str:
    value = str(kind).strip()
    if value not in RESOURCE_KINDS:
        raise InvalidOperationError(
            f"unknown resource kind {kind!r}; expected one of "
            f"{', '.join(RESOURCE_KINDS)}"
        )
    return value


def _validate_name(name: str) -> str:
    value = str(name).strip()
    if not value:
        raise InvalidOperationError("resource name must not be empty")
    if len(value) > 200:
        raise InvalidOperationError(
            "resource name is too long (max 200 characters)"
        )
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise InvalidOperationError(
            "resource name must not contain control characters"
        )
    return value


def _validate_details(details: dict[str, Any] | None) -> dict[str, Any]:
    if details is None:
        return {}
    if not isinstance(details, dict):
        raise InvalidOperationError("details must be a JSON object")
    _check_details(details)
    return dict(details)


def _check_details(value: object) -> None:
    if isinstance(value, dict):
        for item_key, item in value.items():
            if not isinstance(item_key, str):
                raise InvalidOperationError("details keys must be strings")
            normalized = item_key.strip().casefold()
            if normalized in _FORBIDDEN_DETAIL_KEYS:
                raise InvalidOperationError(
                    "details may not carry a filesystem path or biometric "
                    f"data ({item_key!r})"
                )
            if normalized in VALIDATED_DETAIL_KEYS:
                raise InvalidOperationError(
                    f"details key {item_key!r} is reserved"
                )
            _check_details(item)
    elif isinstance(value, list):
        for item in value:
            _check_details(item)
    elif isinstance(value, str):
        if _looks_like_path(value):
            raise InvalidOperationError("details may not carry a filesystem path")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidOperationError("details numbers must be finite")
    elif value is not None and not isinstance(value, (bool, int)):
        raise InvalidOperationError(
            f"details values must be JSON scalars, arrays or objects "
            f"(got {type(value).__name__})"
        )


def _looks_like_path(value: str) -> bool:
    if not value:
        return False
    return PureWindowsPath(value).is_absolute() or (
        PurePosixPath(value).is_absolute() and value.count("/") > 1
    )


__all__ = ["ResourceFile", "ResourceService", "ResourceThumbnail"]
