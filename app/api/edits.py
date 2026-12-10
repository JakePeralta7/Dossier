"""Edit project routes: head bytes, optimistic saves, revisions and exports.

The router is transport only. It parses ``If-Match``, bounds the raw PUT body
and turns service results into responses; every read, compare-and-set, hash
check and path decision belongs to :class:`EditProjectService`. A revision is
served only from bytes the service verified against its recorded sha256, and an
export only after the service resolved the caller's name under the
episode/revision directory.
"""

from __future__ import annotations

import re
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse
from starlette.requests import ClientDisconnect

from app.api.deps import EditProjectServiceDep
from app.api.responses import drop_implausible_range, file_response
from app.api.schemas.common import Page
from app.api.schemas.edits import EditRevisionOut
from app.api.schemas.errors import errors
from app.config import settings
from app.core.exceptions import PayloadTooLargeError
from app.services.edit_projects import PROJECT_SCHEMA_VERSION

router = APIRouter(tags=["edits"])

# The project is opaque bytes to the transport; the editor knows the format.
_PROJECT_MEDIA_TYPE = "application/octet-stream"
_NO_STORE = "no-store"
# Exactly one strong entity tag for a positive revision. ASCII digits only and
# bounded: a huge value must fail as 422, never reach int() and raise.
_MAX_DIGITS = 18
_IF_MATCH = re.compile(r'"rev-([1-9][0-9]{0,17})"')
_BASE_REVISION = re.compile(r"[1-9][0-9]{0,17}")


@router.get(
    "/api/episodes/{episode_id}/edit/project",
    response_class=Response,
    responses={
        200: {
            "description": (
                "The current head revision bytes; ETag and X-Dossier-Revision "
                "carry its number"
            ),
            "content": {_PROJECT_MEDIA_TYPE: {}},
        },
        **errors(404, 422),
    },
)
async def get_edit_project(
    episode_id: UUID, service: EditProjectServiceDep
) -> Response:
    """The head revision bytes with their validator headers.

    ``ETag: "rev-<n>"`` is the value a save must send back as ``If-Match``.
    ``Cache-Control: no-store`` because a project changes on every save.
    """

    row, content = await service.read_head(episode_id)
    return _project_response(row.revision, content)


@router.put(
    "/api/episodes/{episode_id}/edit/project",
    response_model=EditRevisionOut,
    responses=errors(404, 409, 413, 422, 428),
    # The handler streams raw bytes from Request, so FastAPI cannot infer a
    # body parameter on its own; document it for the generated web types.
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/octet-stream": {
                    "schema": {"type": "string", "format": "binary"}
                }
            },
        }
    },
)
async def put_edit_project(
    episode_id: UUID,
    request: Request,
    service: EditProjectServiceDep,
) -> EditRevisionOut:
    """Save one immutable revision of the raw ``.fcproj`` body.

    The body is read with a hard cap: a declared ``Content-Length`` over the
    limit is rejected before reading, and a streamed body stops as soon as it
    crosses the cap instead of being buffered whole.

    An existing project requires ``If-Match: "rev-<n>"`` (strictly one strong
    tag) or the fallback ``X-Dossier-Base-Revision: <n>``. The first save may
    omit both; omitting them once a head exists is 428. ``If-Match: *`` is
    rejected: it would authorize a blind overwrite. A well-formed stale base is
    a 409 from the service's compare-and-set, and the body must be a JSON object
    with ``format`` and ``schema_version == 19``.
    """

    base = _base_revision(request)
    head = await service.head(episode_id)
    current = 0 if head is None else head.head_revision
    if base is None and current > 0:
        raise HTTPException(
            status_code=status.HTTP_428_PRECONDITION_REQUIRED,
            detail=(
                "If-Match is required to replace an existing edit project "
                f'(the current head is "rev-{current}")'
            ),
        )
    content = await _read_bounded(request, settings.edit_max_project_bytes)
    row = await service.store(
        episode_id,
        content=content,
        source="web",
        base_revision=base,
        schema_version=PROJECT_SCHEMA_VERSION,
        expected_head=base,
    )
    return EditRevisionOut.from_row(row)


@router.get(
    "/api/episodes/{episode_id}/edit/revisions",
    response_model=Page[EditRevisionOut],
    responses=errors(404, 422),
)
async def list_edit_revisions(
    episode_id: UUID,
    service: EditProjectServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[EditRevisionOut]:
    """Revision metadata for one episode, newest first."""

    result = await service.revisions(episode_id, limit=limit, offset=offset)
    return Page(
        items=[EditRevisionOut.from_row(row) for row in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/episodes/{episode_id}/edit/revisions/{revision}",
    response_class=Response,
    responses={
        200: {
            "description": "One immutable revision's bytes",
            "content": {_PROJECT_MEDIA_TYPE: {}},
        },
        **errors(404, 422),
    },
)
async def get_edit_revision(
    episode_id: UUID, revision: int, service: EditProjectServiceDep
) -> Response:
    """One revision's bytes with the same validator headers as the head."""

    row, content = await service.read_revision(episode_id, revision)
    return _project_response(row.revision, content)


@router.get(
    "/api/episodes/{episode_id}/edit/exports/{revision}/{name}",
    response_class=FileResponse,
    responses={
        200: {
            "description": "The export file bytes, or the requested range",
            "content": {_PROJECT_MEDIA_TYPE: {}},
        },
        **errors(404, 416, 422),
    },
)
async def download_edit_export(
    episode_id: UUID,
    revision: int,
    name: str,
    service: EditProjectServiceDep,
    request: Request,
) -> Response:
    """Download one export as an attachment, with byte-range support.

    ``name`` must be one plain component: the service rejects separators,
    ``..``, absolute names and control characters, and resolves the file under
    ``exports/<episode>/<revision>``. An unknown revision, a missing file and an
    unsafe name are all 404, and no host path is ever echoed back.
    """

    path = await service.export_file(episode_id, revision, name)
    drop_implausible_range(request)
    response = file_response(path, _PROJECT_MEDIA_TYPE, cache_control=_NO_STORE)
    response.headers["Content-Disposition"] = _attachment(name)
    return response


def _project_response(revision: int, content: bytes) -> Response:
    """The project bytes plus the revision validator shared by both GETs."""

    return Response(
        content=content,
        media_type=_PROJECT_MEDIA_TYPE,
        headers={
            "ETag": f'"rev-{revision}"',
            "X-Dossier-Revision": str(revision),
            "Cache-Control": _NO_STORE,
        },
    )


def _attachment(name: str) -> str:
    """An attachment disposition with an ASCII fallback and the exact name.

    ``filename`` is a sanitized ASCII rendering for old clients; ``filename*``
    carries the real (possibly unicode) name. Both stay within latin-1 headers
    because the fallback is ASCII and the extended value is percent-encoded.
    """

    fallback = "".join(
        char if char.isascii() and char.isprintable() and char not in '"\\' else "_"
        for char in name
    )
    return (
        f'attachment; filename="{fallback}"; '
        f"filename*=utf-8''{quote(name, safe='')}"
    )


def _base_revision(request: Request) -> int | None:
    """The client's base revision, or None for a first save.

    ``If-Match`` is strict: exactly one strong entity tag ``"rev-<n>"`` with
    ``n >= 1``. ``*`` is rejected because it would authorize an unconditional
    overwrite. ``X-Dossier-Base-Revision`` is a plain positive integer and is
    only read when ``If-Match`` is absent.
    """

    if_match = request.headers.get("if-match")
    if if_match is not None:
        value = if_match.strip()
        if value == "*":
            raise HTTPException(
                status_code=422,
                detail='If-Match: * is not supported; send the exact "rev-<n>"',
            )
        match = _IF_MATCH.fullmatch(value)
        if match is None:
            raise HTTPException(
                status_code=422,
                detail='If-Match must be one strong entity tag of the form "rev-<n>"',
            )
        return int(match.group(1))

    fallback = request.headers.get("x-dossier-base-revision")
    if fallback is not None:
        value = fallback.strip()
        if _BASE_REVISION.fullmatch(value) is None:
            raise HTTPException(
                status_code=422,
                detail="X-Dossier-Base-Revision must be a positive integer",
            )
        return int(value)
    return None


async def _read_bounded(request: Request, limit: int) -> bytes:
    """Read the raw body without ever buffering more than ``limit`` bytes.

    The declared length is checked before the first chunk; a chunked upload is
    counted as it arrives and rejected the moment it crosses the cap, so the
    rest of an unbounded stream is never read into memory. Length values are
    ASCII digits of bounded width, so a hostile header cannot overflow int().
    A client that disconnects mid-upload is a quiet 400, not a traceback.
    """

    declared = request.headers.get("content-length")
    if declared is not None:
        if (
            not declared.isascii()
            or not declared.isdigit()
            or len(declared) > _MAX_DIGITS
        ):
            raise PayloadTooLargeError(
                "the project body length is not a valid byte count"
            )
        if int(declared) > limit:
            raise PayloadTooLargeError(
                f"the project is {declared} bytes; the limit is {limit}"
            )
    chunks: list[bytes] = []
    total = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                raise PayloadTooLargeError(
                    f"the project exceeds the {limit}-byte limit"
                )
            chunks.append(chunk)
    except ClientDisconnect as exc:
        raise HTTPException(
            status_code=400, detail="the client disconnected during the upload"
        ) from exc
    return b"".join(chunks)


__all__ = ["router"]
