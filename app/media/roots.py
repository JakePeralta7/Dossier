"""Configured read-only media roots.

A *media root* is a directory that is already mounted into the container. The
mount itself is typically an rclone FUSE mount (SMB or S3) or a Docker
volume/bind mount; the application only ever sees a normal POSIX directory.
Source rows name a root and store a path relative to it, so an episode can live
on the NAS while its workspace, analysis and labels stay in ``datasets_dir``.

The configuration is a JSON array in ``DOSSIER_MEDIA_ROOTS`` or in the JSON file
named by ``DOSSIER_MEDIA_ROOTS_FILE``::

    [
      {"name": "podcasts", "kind": "smb", "path": "/media/podcasts"},
      {"name": "archive", "kind": "s3", "path": "/media/archive", "read_only": true}
    ]

Secrets belong in the volume/rclone configuration, never here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.media.storage import resolve_under

RootKind = Literal["local", "smb", "s3"]
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(frozen=True, slots=True)
class MediaRoot:
    name: str
    kind: RootKind
    path: Path
    read_only: bool = True
    description: str = ""


def _payload() -> Any:
    if settings.media_roots_file is not None:
        path = Path(settings.media_roots_file)
        try:
            return json.loads(path.read_text("utf-8"))
        except OSError as exc:
            raise InvalidOperationError(
                f"media roots file cannot be read: {path}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise InvalidOperationError(
                f"media roots file is not valid JSON: {path}: {exc}"
            ) from exc
    raw = (settings.media_roots or "").strip()
    if not raw:
        return []
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidOperationError(
            f"DOSSIER_MEDIA_ROOTS is not valid JSON: {exc}"
        ) from exc


def parse_media_roots(payload: Any) -> dict[str, MediaRoot]:
    if not isinstance(payload, list):
        raise InvalidOperationError("media roots must be a JSON array")
    roots: dict[str, MediaRoot] = {}
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise InvalidOperationError(f"media root #{index} must be an object")
        name = str(item.get("name", "") or "").strip()
        if not _NAME.fullmatch(name):
            raise InvalidOperationError(
                f"media root #{index} has an invalid name {name!r}; "
                "use lowercase letters, digits, '-' or '_'"
            )
        if name in roots:
            raise InvalidOperationError(f"duplicate media root {name!r}")
        kind = str(item.get("kind", "local") or "local").strip().lower()
        if kind not in {"local", "smb", "s3"}:
            raise InvalidOperationError(
                f"media root {name!r} has unknown kind {kind!r}"
            )
        raw_path = str(item.get("path", "") or "").strip()
        if not raw_path:
            raise InvalidOperationError(f"media root {name!r} needs a path")
        path = Path(raw_path)
        if not path.is_absolute():
            raise InvalidOperationError(
                f"media root {name!r} path must be absolute: {raw_path}"
            )
        roots[name] = MediaRoot(
            name=name,
            kind=kind,  # type: ignore[arg-type]
            path=path,
            read_only=bool(item.get("read_only", True)),
            description=str(item.get("description", "") or ""),
        )
    return roots


def media_roots() -> dict[str, MediaRoot]:
    return parse_media_roots(_payload())


def list_media_roots() -> list[MediaRoot]:
    return sorted(media_roots().values(), key=lambda root: root.name)


def get_media_root(name: str) -> MediaRoot | None:
    return media_roots().get(name)


def require_media_root(name: str) -> MediaRoot:
    root = get_media_root(name)
    if root is None:
        raise InvalidOperationError(
            f"unknown media root {name!r}; configure DOSSIER_MEDIA_ROOTS"
        )
    if not root.path.is_dir():
        raise InvalidOperationError(
            f"media root {name!r} is not mounted at {root.path}"
        )
    return root


def resolve_root_path(name: str, relative: str | Path) -> Path:
    """Resolve a path under one configured root, rejecting traversal."""

    root = require_media_root(name)
    try:
        return resolve_under(root.path, relative)
    except ValueError as exc:
        raise InvalidOperationError(
            f"path {relative!r} escapes media root {name!r}"
        ) from exc


def resolve_source_path(
    datasets_dir: Path, source_root: str, relative: str
) -> Path:
    """Resolve ``source.path`` using its root (empty means the dataset)."""

    if not source_root:
        try:
            return resolve_under(datasets_dir, relative)
        except ValueError as exc:
            raise InvalidOperationError(
                f"source path is outside the dataset: {relative}"
            ) from exc
    return resolve_root_path(source_root, relative)


def validate_media_roots() -> list[str]:
    """Startup validation: names, paths and mounts must all be usable."""

    try:
        roots = media_roots()
    except InvalidOperationError as exc:
        return [str(exc)]
    errors: list[str] = []
    for root in roots.values():
        if not root.path.is_dir():
            errors.append(f"media root {root.name!r} is not mounted at {root.path}")
    return errors


def root_as_dict(root: MediaRoot) -> dict[str, object]:
    return {
        "name": root.name,
        "kind": root.kind,
        "path": str(root.path),
        "read_only": root.read_only,
        "description": root.description,
    }


__all__ = [
    "MediaRoot",
    "get_media_root",
    "list_media_roots",
    "media_roots",
    "parse_media_roots",
    "require_media_root",
    "resolve_root_path",
    "resolve_source_path",
    "root_as_dict",
    "validate_media_roots",
]
