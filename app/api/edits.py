"""Edit project routes: head bytes, optimistic saves, revisions and exports.

The router is transport only. It parses ``If-Match``, bounds the raw PUT body
and turns service results into responses; every read, compare-and-set, hash
check and path decision belongs to :class:`EditProjectService`. A revision is
served only from bytes the service verified against its recorded sha256, and an
export only after the service resolved the caller's name under the
episode/revision directory.

The editor session routes add one more layer: a short-lived HMAC capability
minted by :class:`EditSessionService` names the project, the episode's masters
and the active resources with virtual names. The router never builds a path and
never logs the token. The desktop bundle reuses that capability and streams the
head project with every file it opens through a streaming zip writer, so a
~30 GiB download is never staged on the server.
"""

from __future__ import annotations

import re
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, StreamingResponse
from starlette.requests import ClientDisconnect

from app.api.deps import (
    EditBundleServiceDep,
    EditProjectServiceDep,
    EditSessionServiceDep,
    EditTranslationServiceDep,
    EpisodeServiceDep,
    JobQueueDep,
    JobServiceDep,
)
from app.api.responses import (
    drop_implausible_range,
    drop_range,
    file_response,
    store_file_response,
)
from app.api.schemas.common import Page
from app.api.schemas.edits import (
    EditBundleOut,
    EditRevisionOut,
    EditSessionOut,
)
from app.api.schemas.errors import errors
from app.api.schemas.jobs import JobOut
from app.config import settings
from app.core.exceptions import PayloadTooLargeError, UnauthorizedError
from app.edit.token import MAX_TOKEN_CHARS, UNAUTHORIZED_DETAIL
from app.services.edit_bundle_zip import zip_archive
from app.services.edit_bundles import BundlePlan
from app.services.edit_projects import PROJECT_SCHEMA_VERSION
from app.services.edit_sessions import ServedFile

router = APIRouter(tags=["edits"])

# The project is opaque bytes to the transport; the editor knows the format.
_PROJECT_MEDIA_TYPE = "application/octet-stream"
# A bundle is one zip archive; nothing is compressed twice, so the type is the
# archive's own and never a video type.
_BUNDLE_MEDIA_TYPE = "application/zip"
_NO_STORE = "no-store"
# The capability header is preferred over the query: a query string lands in
# access logs, and the token must never be logged.
_EDIT_TOKEN_HEADER = "x-dossier-edit-token"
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
                "The current head revision bytes (or the translated browser "
                "project with browser=1); ETag and X-Dossier-Revision carry "
                "its number"
            ),
            "content": {_PROJECT_MEDIA_TYPE: {}},
        },
        **errors(401, 404, 409, 413, 422),
    },
)
async def get_edit_project(
    episode_id: UUID,
    request: Request,
    service: EditProjectServiceDep,
    sessions: EditSessionServiceDep,
    translations: EditTranslationServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
    browser: Annotated[bool, Query()] = False,
) -> Response:
    """The head revision bytes with their validator headers.

    ``ETag: "rev-<n>"`` is the value a save must send back as ``If-Match``.
    ``Cache-Control: no-store`` because a project changes on every save.

    A supplied editor token (header or query) must name this episode's active
    session; without a token the route behaves as before, because the token is
    a capability for the media names, not authentication for the project.

    With ``browser=1`` the token is mandatory and the bytes are translated for
    the session's virtual media (never a host path). A session whose base moved
    is 409 so the client re-opens one instead of editing a stale copy.
    """

    supplied = _edit_token(request, token)
    if browser:
        revision, content = await translations.browser_project(
            episode_id, token=supplied
        )
        return _project_response(revision, content)
    if supplied is not None:
        sessions.authorize(episode_id, supplied)
    row, content = await service.read_head(episode_id)
    return _project_response(row.revision, content)


@router.put(
    "/api/episodes/{episode_id}/edit/project",
    response_model=EditRevisionOut,
    responses=errors(401, 404, 409, 413, 422, 428),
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
    translations: EditTranslationServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
    browser: Annotated[bool, Query()] = False,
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

    With ``browser=1`` the token is mandatory, the body is the browser project
    and it is reverse-translated before the same store: a stale session base or
    an unknown virtual media name fails before anything is written.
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
    if browser:
        row = await translations.save_browser_project(
            episode_id,
            token=_edit_token(request, token),
            content=content,
            base_revision=base,
        )
    else:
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
    ``..``, absolute names and control characters, and resolves the export
    through its sidecar marker (a media file without one is invisible). An
    unknown revision, a missing marker and an unsafe name are all 404, and
    no host path is ever echoed back.
    """

    resolved = await service.resolve_export(episode_id, revision, name)
    if resolved.path is None and resolved.store is not None and resolved.key is not None:
        response = await store_file_response(
            request,
            resolved.store,
            resolved.key,
            media_type=_PROJECT_MEDIA_TYPE,
            size_bytes=resolved.size_bytes,
            cache_control=_NO_STORE,
            last_modified=resolved.last_modified,
            header_only=request.method == "HEAD",
        )
    else:
        drop_implausible_range(request)
        assert resolved.path is not None  # noqa: S101 - store handles returned above
        response = file_response(
            resolved.path, _PROJECT_MEDIA_TYPE, cache_control=_NO_STORE
        )
    response.headers["Content-Disposition"] = _attachment(name)
    return response


# ------------------------------------------------------------------ session


@router.post(
    "/api/episodes/{episode_id}/edit/session",
    response_model=EditSessionOut,
    responses=errors(404, 422),
)
async def create_edit_session(
    episode_id: UUID,
    sessions: EditSessionServiceDep,
) -> EditSessionOut:
    """Open (or replace) the editor session for one episode.

    The project head must exist. Every media URL serves the source master
    object itself, so opening the editor never queues a job and never waits for
    an encode. A newer session invalidates the previous token.
    """

    session = await sessions.prepare(episode_id)
    return EditSessionOut.from_session(session)


@router.post(
    "/api/episodes/{episode_id}/edit/build",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    responses=errors(404, 422),
)
async def build_edit_project(
    episode_id: UUID,
    episodes: EpisodeServiceDep,
    jobs: JobServiceDep,
    queue: JobQueueDep,
) -> JobOut:
    """Queue a fresh FilmCraft project build (a new revision on success).

    This is the bootstrap path for editing: an editor session requires an
    existing project head, and until now the only way to create the first
    revision was the generic jobs endpoint. Rebuilding after a succeeded
    build always queues a new run (``rerun_succeeded``).
    """

    await episodes.detail(episode_id)
    job = await jobs.create(
        "filmcraft_build", episode_id=episode_id, rerun_succeeded=True
    )
    job = await jobs.enqueue(job, queue)
    return JobOut.model_validate(job)


@router.get(
    "/api/episodes/{episode_id}/edit/media/{name}",
    response_class=FileResponse,
    responses={
        200: {
            "description": (
                "The master bytes in the master's own content type "
                "(for example video/mp4, video/quicktime or audio/wav; "
                "application/octet-stream for a container the media types do "
                "not name), or the requested range"
            ),
            "content": {
                "video/mp4": {},
                "video/quicktime": {},
                "audio/wav": {},
                "application/octet-stream": {},
            },
        },
        **errors(401, 404, 416, 422),
    },
)
async def get_edit_media(
    episode_id: UUID,
    name: str,
    request: Request,
    sessions: EditSessionServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
) -> Response:
    """Serve one session-allowlisted media name with byte-range support.

    The bytes are always the source master; a name outside the session, an
    unknown or expired token and another episode's token are all the same
    401/404, so file existence never leaks.
    """

    served = await sessions.media(
        episode_id, name, token=_edit_token(request, token)
    )
    return await _serve_session_file(request, served)


@router.head(
    "/api/episodes/{episode_id}/edit/media/{name}",
    response_class=FileResponse,
    responses=errors(401, 404, 422),
)
async def head_edit_media(
    episode_id: UUID,
    name: str,
    request: Request,
    sessions: EditSessionServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
) -> Response:
    """The GET headers for one media name, without a body or range handling."""

    served = await sessions.media(
        episode_id, name, token=_edit_token(request, token)
    )
    return await _serve_session_file(request, served, header_only=True)


@router.get(
    "/api/episodes/{episode_id}/edit/resources/{name}",
    response_class=FileResponse,
    responses={
        200: {
            "description": "The resource bytes, or the requested range",
            "content": {"application/octet-stream": {}},
        },
        **errors(401, 404, 416, 422),
    },
)
async def get_edit_resource(
    episode_id: UUID,
    name: str,
    request: Request,
    sessions: EditSessionServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
) -> Response:
    """Serve one active show resource under its session virtual name."""

    served = await sessions.resource(
        episode_id, name, token=_edit_token(request, token)
    )
    return await _serve_session_file(request, served)


@router.head(
    "/api/episodes/{episode_id}/edit/resources/{name}",
    response_class=FileResponse,
    responses=errors(401, 404, 422),
)
async def head_edit_resource(
    episode_id: UUID,
    name: str,
    request: Request,
    sessions: EditSessionServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
) -> Response:
    """The GET headers for one resource name, without a body or range handling."""

    served = await sessions.resource(
        episode_id, name, token=_edit_token(request, token)
    )
    return await _serve_session_file(request, served, header_only=True)


# ------------------------------------------------------------ desktop bundle


@router.get(
    "/api/episodes/{episode_id}/edit/bundle",
    response_model=EditBundleOut,
    responses=errors(401, 404, 409, 413, 422),
)
async def get_edit_bundle(
    episode_id: UUID,
    request: Request,
    bundles: EditBundleServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
) -> EditBundleOut:
    """The desktop bundle's size before a byte of it moves.

    The bundle is the head project plus every master and resource it opens,
    laid out for the official desktop build. Its size is stated up front
    because a large episode is tens of gigabytes. A session whose base moved is
    a 409, exactly like the browser project route, so a bundle never mixes an
    old project with a newer head.
    """

    plan = await bundles.plan(episode_id, token=_edit_token(request, token))
    return EditBundleOut.from_plan(episode_id, plan)


@router.get(
    "/api/episodes/{episode_id}/edit/bundle/download",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "The desktop editing bundle, streamed: the head project at the "
                "archive root and every master/resource it opens under files/, "
                "with zip64 entries and no server-side staging"
            ),
            "content": {_BUNDLE_MEDIA_TYPE: {}},
        },
        **errors(401, 404, 409, 413, 422),
    },
)
async def download_edit_bundle(
    episode_id: UUID,
    request: Request,
    bundles: EditBundleServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
) -> Response:
    """Stream the desktop editing bundle as a zip archive.

    Nothing is staged: the archive is produced as it is sent, one bounded
    chunk at a time from the stored masters. The plan is resolved (and every
    file HEADed) before the first byte, so an unknown session, a stale base
    and a missing master are the usual JSON envelope instead of a truncated
    archive. A client that disconnects closes its store streams.

    A ``HEAD`` answers the size headers without building anything, and the
    archive is named after the episode and revision, never after the token.
    """

    plan = await bundles.plan(episode_id, token=_edit_token(request, token))
    return StreamingResponse(
        zip_archive(plan.project_name, plan.project_bytes, plan.entries),
        media_type=_BUNDLE_MEDIA_TYPE,
        headers=_bundle_headers(plan),
    )


@router.head(
    "/api/episodes/{episode_id}/edit/bundle/download",
    response_class=Response,
    responses=errors(401, 404, 409, 413, 422),
)
async def head_edit_bundle(
    episode_id: UUID,
    request: Request,
    bundles: EditBundleServiceDep,
    token: Annotated[str | None, Query(max_length=MAX_TOKEN_CHARS)] = None,
) -> Response:
    """The download headers (including the bundle size) without building it.

    The plan still resolves the session and HEADs every file, so the size is
    the one the archive will have; no zip byte is produced.
    """

    plan = await bundles.plan(episode_id, token=_edit_token(request, token))
    response = Response(
        status_code=200,
        headers=_bundle_headers(plan),
        media_type=_BUNDLE_MEDIA_TYPE,
    )
    # A HEAD sends no body, so its Content-Length must not describe a zero-byte
    # archive: the payload size rides X-Dossier-Bundle-Bytes instead.
    del response.headers["content-length"]
    return response


def _bundle_headers(plan: BundlePlan) -> dict[str, str]:
    """The attachment and size headers shared by the bundle GET and HEAD."""

    return {
        "Content-Disposition": _attachment(plan.archive_name),
        "Cache-Control": _NO_STORE,
        # The archive's payload size (every entry's bytes); the zip headers add
        # a few hundred bytes, and a HEAD can report it cheaply.
        "X-Dossier-Bundle-Bytes": str(plan.size_bytes),
    }


async def _serve_session_file(
    request: Request, served: ServedFile, *, header_only: bool = False
) -> Response:
    """One allowlisted session blob: store stream or local file, same contract."""

    if served.path is None and served.store is not None and served.key is not None:
        return await store_file_response(
            request,
            served.store,
            served.key,
            media_type=served.media_type,
            size_bytes=served.size_bytes if served.size_bytes is not None else 0,
            cache_control=_NO_STORE,
            last_modified=served.last_modified,
            header_only=header_only,
        )
    if header_only:
        drop_range(request)
    else:
        drop_implausible_range(request)
    assert served.path is not None  # noqa: S101 - store handles returned above
    response = file_response(served.path, served.media_type, cache_control=_NO_STORE)
    if header_only:
        return Response(status_code=200, headers=dict(response.headers))
    return response


def _edit_token(request: Request, query: str | None) -> str | None:
    """The capability from the allowlisted header or the query string.

    The header wins because a query string is written to access logs. Two
    different values are never guessed between: that request is rejected.
    """

    header = request.headers.get(_EDIT_TOKEN_HEADER)
    if header is not None and query is not None and header != query:
        raise UnauthorizedError(UNAUTHORIZED_DETAIL)
    return header if header is not None else query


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
