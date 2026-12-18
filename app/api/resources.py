"""Show resource routes: catalog lifecycle, file bytes and thumbnails.

Every route goes through :class:`ResourceService`, which re-checks the show
scope: a resource id from another show is a 404, never a 403. A path is never
built here; the file and thumbnail endpoints only serve what the service
resolved under ``resources_dir``.
"""

from __future__ import annotations

import json
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response

from app.api.deps import ResourceServiceDep
from app.api.responses import (
    drop_implausible_range,
    drop_range,
    etag_matches,
    file_response,
    not_modified,
    store_file_response,
)
from app.api.schemas.common import Page
from app.api.schemas.errors import errors
from app.api.schemas.resources import ResourceOut, ResourceUpdate
from app.media.storage import UploadItem
from app.services.resource_dtos import resource_dto
from app.services.resources import ResourceFile

router = APIRouter(tags=["resources"])

# Resources are private to one deployment: the browser may keep a copy but must
# revalidate it before reuse. Set explicitly because the global middleware
# would otherwise stamp ``no-store`` on every API response.
_PRIVATE_REVALIDATE = "private, max-age=0, must-revalidate"


@router.get(
    "/api/shows/{show_id}/resources",
    response_model=Page[ResourceOut],
    responses=errors(404, 422),
)
async def list_resources(
    show_id: UUID,
    service: ResourceServiceDep,
    kind: Annotated[str | None, Query(max_length=32)] = None,
    include_archived: bool = False,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[ResourceOut]:
    result = await service.list(
        show_id,
        kind=kind,
        include_archived=include_archived,
        limit=limit,
        offset=offset,
    )
    return Page(
        items=[ResourceOut.from_dto(resource_dto(row)) for row in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/api/shows/{show_id}/resources",
    response_model=ResourceOut,
    status_code=201,
    responses=errors(404, 409, 413, 415, 422),
)
async def create_resource(
    show_id: UUID,
    service: ResourceServiceDep,
    kind: Annotated[str, Form()],
    name: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
    metadata: Annotated[str | None, Form()] = None,
) -> ResourceOut:
    try:
        row = await service.create(
            show_id,
            kind=kind,
            name=name,
            upload=UploadItem(filename=file.filename or "", stream=file.file),
            details=_metadata(metadata),
        )
    finally:
        await file.close()
    return ResourceOut.from_dto(resource_dto(row))


@router.patch(
    "/api/shows/{show_id}/resources/{resource_id}",
    response_model=ResourceOut,
    responses=errors(404, 409, 422),
)
async def update_resource(
    show_id: UUID,
    resource_id: UUID,
    payload: ResourceUpdate,
    service: ResourceServiceDep,
) -> ResourceOut:
    row = await service.update(show_id, resource_id, name=payload.name, details=payload.metadata)
    return ResourceOut.from_dto(resource_dto(row))


@router.post(
    "/api/shows/{show_id}/resources/{resource_id}/replace",
    response_model=ResourceOut,
    status_code=201,
    responses=errors(404, 409, 413, 415, 422),
)
async def replace_resource(
    show_id: UUID,
    resource_id: UUID,
    service: ResourceServiceDep,
    file: Annotated[UploadFile, File()],
    metadata: Annotated[str | None, Form()] = None,
) -> ResourceOut:
    try:
        row = await service.replace(
            show_id,
            resource_id,
            UploadItem(filename=file.filename or "", stream=file.file),
            details=_metadata(metadata),
        )
    finally:
        await file.close()
    return ResourceOut.from_dto(resource_dto(row))


@router.post(
    "/api/shows/{show_id}/resources/{resource_id}/archive",
    response_model=ResourceOut,
    responses=errors(404, 422),
)
async def archive_resource(
    show_id: UUID,
    resource_id: UUID,
    service: ResourceServiceDep,
) -> ResourceOut:
    return ResourceOut.from_dto(resource_dto(await service.archive(show_id, resource_id)))


@router.post(
    "/api/shows/{show_id}/resources/{resource_id}/restore",
    response_model=ResourceOut,
    responses=errors(404, 409, 422),
)
async def restore_resource(
    show_id: UUID,
    resource_id: UUID,
    service: ResourceServiceDep,
) -> ResourceOut:
    return ResourceOut.from_dto(resource_dto(await service.restore(show_id, resource_id)))


@router.get(
    "/api/shows/{show_id}/resources/{resource_id}/file",
    response_class=FileResponse,
    responses={
        200: {
            "description": "The resource file bytes, or the requested range",
            "content": {"application/octet-stream": {}},
        },
        **errors(404, 416, 422),
    },
)
async def get_resource_file(
    show_id: UUID,
    resource_id: UUID,
    service: ResourceServiceDep,
    request: Request,
) -> Response:
    return await _serve_file(request, await service.resolve_file(show_id, resource_id))


@router.head(
    "/api/shows/{show_id}/resources/{resource_id}/file",
    response_class=FileResponse,
    responses=errors(404, 422),
)
async def head_resource_file(
    show_id: UUID,
    resource_id: UUID,
    service: ResourceServiceDep,
    request: Request,
) -> Response:
    return await _serve_file(
        request,
        await service.resolve_file(show_id, resource_id),
        header_only=True,
    )


@router.get(
    "/api/shows/{show_id}/resources/{resource_id}/thumb",
    response_class=FileResponse,
    responses={
        200: {
            "description": "The cached JPEG preview",
            "content": {"image/jpeg": {}},
        },
        **errors(404, 415, 422),
    },
)
async def get_resource_thumb(
    show_id: UUID,
    resource_id: UUID,
    service: ResourceServiceDep,
    request: Request,
) -> Response:
    thumb = await service.thumbnail(show_id, resource_id)
    etag = f'"thumb-{thumb.sha256}"'
    if thumb.path is None and thumb.store is not None and thumb.key is not None:
        return await store_file_response(
            request,
            thumb.store,
            thumb.key,
            media_type="image/jpeg",
            size_bytes=thumb.size_bytes if thumb.size_bytes is not None else 0,
            etag=etag,
            cache_control=_PRIVATE_REVALIDATE,
            last_modified=thumb.last_modified,
        )
    if etag_matches(request.headers.get("if-none-match"), etag):
        return not_modified(etag, cache_control=_PRIVATE_REVALIDATE)
    drop_implausible_range(request)
    assert thumb.path is not None  # noqa: S101 - store handles returned above
    return file_response(
        thumb.path,
        "image/jpeg",
        etag=etag,
        cache_control=_PRIVATE_REVALIDATE,
    )


async def _serve_file(
    request: Request, handle: ResourceFile, *, header_only: bool = False
) -> Response:
    """The blob with its validator, or a 304 when the client already has it."""

    etag = f'"{handle.sha256}"'
    if handle.path is None and handle.store is not None and handle.key is not None:
        return await store_file_response(
            request,
            handle.store,
            handle.key,
            media_type=handle.mime,
            size_bytes=handle.size_bytes,
            etag=etag,
            cache_control=_PRIVATE_REVALIDATE,
            last_modified=handle.last_modified,
            header_only=header_only,
        )
    if etag_matches(request.headers.get("if-none-match"), etag):
        return not_modified(etag, cache_control=_PRIVATE_REVALIDATE)
    if header_only:
        drop_range(request)
    else:
        drop_implausible_range(request)
    assert handle.path is not None  # noqa: S101 - store handles returned above
    return file_response(
        handle.path,
        handle.mime,
        etag=etag,
        cache_control=_PRIVATE_REVALIDATE,
    )


def _metadata(value: str | None) -> Any:
    """Decode the optional metadata form field; the service validates it.

    A malformed JSON document is a request error (422). A well-formed value
    that is not an object is passed through on purpose: the service rejects it
    with the same rule it applies to every caller.
    """

    if value is None or not value.strip():
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="metadata must be valid JSON") from exc


__all__ = ["router"]
