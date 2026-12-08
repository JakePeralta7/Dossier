"""Shared plumbing for the file-set exports.

Both exports publish a directory as one unit: a complete tree is written into
a sibling temporary directory, fsynced, and then swapped into place. A crash
before the swap leaves the previous tree untouched, and a crash between the
two renames restores it. The canonical digest is the same in both manifests, so
a roster hash means the same thing everywhere.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from uuid import uuid4

from app.media.storage import sha256_file


def canonical_digest(value: object) -> str:
    """SHA-256 of the canonical JSON form (sorted keys, no whitespace)."""

    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_digest(path: Path) -> dict[str, int | str]:
    """The manifest entry for one written file: its SHA-256 and byte size."""

    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


def fsync_file(path: Path) -> None:
    """Flush one file's bytes to disk.

    Windows only fsyncs writable handles, so the file is opened read/write and
    falls back to read-only (where POSIX allows fsync) for a read-only file.
    """

    try:
        descriptor = os.open(path, os.O_RDWR)
        writable = True
    except OSError:
        descriptor = os.open(path, os.O_RDONLY)
        writable = False
    try:
        try:
            os.fsync(descriptor)
        except OSError:
            if writable:
                raise
    finally:
        os.close(descriptor)


def fsync_directory(path: Path) -> None:
    """Best effort: Windows cannot open a directory for fsync, POSIX can."""

    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def publish_directory(temporary: Path, target: Path) -> None:
    """Fsync the finished tree, then swap it in for ``target``.

    POSIX cannot rename over a non-empty directory and Windows cannot replace
    one at all, so an existing target is renamed aside first. Both renames are
    atomic: a failure between them puts the old tree back.
    """

    _fsync_tree(temporary)
    fsync_directory(target.parent)

    backup = target.parent / f".{target.name}.old-{uuid4().hex}"
    moved_aside = False
    if target.exists():
        target.rename(backup)
        moved_aside = True
    try:
        temporary.rename(target)
    except BaseException:
        if moved_aside and backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if moved_aside:
        shutil.rmtree(backup, ignore_errors=True)


def _fsync_tree(root: Path) -> None:
    directories = [root]
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            directories.append(path)
        elif path.is_file():
            fsync_file(path)
    for directory in reversed(directories):
        fsync_directory(directory)


__all__ = [
    "canonical_digest",
    "file_digest",
    "fsync_directory",
    "fsync_file",
    "publish_directory",
]
