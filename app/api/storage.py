"""Storage roots: list configured mounts and browse them without uploading."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import APIRouter, Query

from app.api.schemas.errors import errors
from app.core.exceptions import InvalidOperationError
from app.media.roots import (
    list_media_roots,
    require_media_root,
    resolve_root_path,
    root_as_dict,
)

router = APIRouter(tags=["storage"])

_MEDIA_SUFFIXES = frozenset(
    {
        ".mp4",
        ".mov",
        ".m4v",
        ".mkv",
        ".webm",
        ".avi",
        ".mts",
        ".mxf",
        ".wav",
        ".flac",
        ".aif",
        ".aiff",
        ".m4a",
        ".mp3",
        ".opus",
        ".ogg",
    }
)


@router.get("/api/storage/roots", responses=errors(422))
async def storage_roots() -> list[dict[str, object]]:
    """The read-only media roots the UI may offer in the add-episode dialog."""

    return [root_as_dict(root) for root in list_media_roots()]


@router.get(
    "/api/storage/roots/{name}/browse",
    responses=errors(422),
)
async def browse_root(
    name: str,
    path: Annotated[str, Query(max_length=4096)] = "",
) -> list[dict[str, object]]:
    """List one directory under a root. Only directories and media are shown."""

    root = require_media_root(name)
    target = resolve_root_path(name, path)
    if not target.is_dir():
        raise InvalidOperationError(f"not a directory: {path or '/'}")
    entries = await anyio.to_thread.run_sync(_entries, target, root.path, path)
    return entries


def _entries(target: Path, root: Path, relative: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    try:
        children = list(target.iterdir())
    except OSError as exc:
        raise InvalidOperationError(f"cannot read {relative or '/'}: {exc}") from exc
    for child in children:
        if child.name.startswith("."):
            continue
        try:
            is_dir = child.is_dir()
            if not is_dir and child.suffix.lower() not in _MEDIA_SUFFIXES:
                continue
            size = 0 if is_dir else child.stat().st_size
        except OSError:
            continue
        rows.append(
            {
                "name": child.name,
                "path": child.relative_to(root).as_posix(),
                "is_dir": is_dir,
                "size": size,
                "media_type": (
                    "directory"
                    if is_dir
                    else (mimetypes.guess_type(child.name)[0] or "application/octet-stream")
                ),
            }
        )
    rows.sort(key=lambda row: (not bool(row["is_dir"]), str(row["name"]).lower()))
    return rows


__all__ = ["router"]
