"""Hashing, slugging and the on-disk episode layout.

Nothing here imports the API, services, repositories or ORM models. Paths are
plain :class:`pathlib.Path` values; the database stores them as POSIX strings
relative to ``settings.datasets_dir`` so the dataset can be moved as a unit.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import BinaryIO

import anyio

CHUNK_SIZE = 1024 * 1024
_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


@dataclass(frozen=True, slots=True)
class UploadItem:
    """A transport-neutral uploaded file: a relative name and a readable stream."""

    filename: str
    stream: BinaryIO


def sha256_file(path: Path | str, *, chunk_size: int = CHUNK_SIZE) -> str:
    """Hash a file in bounded chunks; blocking, so call :func:`sha256_file_async`."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


async def sha256_file_async(path: Path | str, *, chunk_size: int = CHUNK_SIZE) -> str:
    return await anyio.to_thread.run_sync(
        partial(sha256_file, Path(path), chunk_size=chunk_size)
    )


def slugify(value: str, *, fallback: str = "episode", max_length: int = 80) -> str:
    """A stable, path-safe directory name.

    Keeps unicode word characters (Hebrew titles remain readable), drops
    separators and leading/trailing dots, and never returns ``.``/``..`` or a
    Windows device name.
    """

    text = re.sub(r"[^\w.-]+", "-", str(value).strip().lower(), flags=re.UNICODE)
    text = text.strip("-._")[:max_length].strip("-._")
    if not text or text in {".", ".."}:
        text = fallback
    if text.lower() in _RESERVED_NAMES:
        text = f"{text}-episode"
    return text or fallback


def ensure_episode_dir(datasets_dir: Path, show_name: str, episode_name: str) -> Path:
    """Create and return ``shows/<show>/<episode>`` without overwriting anything."""

    root = datasets_dir.resolve()
    show_dir = root / "shows" / slugify(show_name, fallback="show")
    show_dir.mkdir(parents=True, exist_ok=True)

    base = slugify(episode_name, fallback="episode")
    index = 1
    while True:
        name = base if index == 1 else f"{base}-{index}"
        candidate = show_dir / name
        try:
            candidate.mkdir()
        except FileExistsError:
            index += 1
            continue
        return candidate


def store_file(source: Path, destination: Path, *, move: bool) -> None:
    """Copy (or move) one file into the episode directory."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    if move:
        shutil.move(str(source), str(destination))
    else:
        shutil.copy2(source, destination)


def write_episode_toml(
    episode_dir: Path,
    *,
    kind: str,
    language: str,
    title: str,
    angles: Sequence[tuple[str, str, str]],
    audio: Sequence[tuple[str, str, float, int | None]],
) -> Path:
    """Write the dataset's ``episode.toml`` manifest.

    ``angles`` are ``(key, relative_path, role)`` triples and ``audio`` are
    ``(speaker, relative_path, gain_db, stream)`` tuples, both relative to the
    episode directory as required by plan section 8. ``stream`` is the absolute
    ffprobe audio index when the microphone is an embedded track.
    """

    lines = [
        f"kind = {_toml_string(kind)}",
        f"language = {_toml_string(language)}",
        f"title = {_toml_string(title)}",
    ]
    for key, relative, role in angles:
        lines.extend(
            (
                "",
                "[[angles]]",
                f"key = {_toml_string(key)}",
                f"path = {_toml_string(relative)}",
                f"role = {_toml_string(role)}",
            )
        )
    for speaker, relative, gain_db, stream in audio:
        lines.extend(
            (
                "",
                "[[audio]]",
                f"speaker = {_toml_string(speaker)}",
                f"path = {_toml_string(relative)}",
                f"gain_db = {gain_db!r}",
            )
        )
        if stream is not None:
            lines.append(f"stream = {int(stream)}")
    path = episode_dir / "episode.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def safe_relative_path(name: str) -> Path:
    """Validate an upload's relative name and return it as a path.

    Rejects absolute paths, drive letters, ``..`` segments and empty names so a
    multipart client cannot write outside the staging directory. It also
    rejects what Windows (NTFS or SMB) refuses: reserved device names with or
    without an extension, trailing dots or spaces, control characters,
    ``<>"|?*``, and components longer than 255 characters.
    """

    normalized = str(name).replace("\\", "/")
    if not normalized:
        raise ValueError("uploaded file has no name")
    parts = normalized.split("/")
    for part in parts:
        unsafe = (
            part in {"", ".", ".."}
            or ":" in part
            or part[-1] in {".", " "}
            or any(ord(char) < 32 or ord(char) == 127 for char in part)
            or any(char in '<>"|?*' for char in part)
            or len(part) > 255
            or part.split(".", 1)[0].rstrip(" .").casefold() in _RESERVED_NAMES
        )
        if unsafe:
            raise ValueError(f"unsafe upload path: {name!r}")
    path = Path(*parts)
    if path.is_absolute():
        raise ValueError(f"unsafe upload path: {name!r}")
    return path


def stage_uploads_with_digests(
    items: Sequence[UploadItem],
    upload_dir: Path,
    *,
    max_files: int,
    max_bytes: int,
) -> tuple[Path, Path, dict[str, str]]:
    """Write uploads under a fresh temp directory, preserving relative paths.

    Returns ``(temp_root, bundle_root, digests)`` where ``digests`` maps each
    staged file's POSIX relative path to its SHA-256, computed during the same
    pass that copies the bytes (the copy already reads every byte, so hashing
    separately would be a second full read). A browser folder upload usually has one
    top-level directory (``MyEpisode/angles/...``); ``bundle_root`` descends into
    it so discovery sees ``angles/`` at the root it expects.

    Names are compared casefolded and each file is created with ``O_EXCL`` so an
    upload can never overwrite another on a case-insensitive filesystem. The
    file-count and total-byte quotas are enforced while staging; any failure
    removes the whole temp tree.
    """

    if not items:
        raise ValueError("no files were uploaded")
    if len(items) > max_files:
        raise ValueError(
            f"too many files: {len(items)} exceeds the {max_files}-file upload quota"
        )
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix="dossier-upload-", dir=upload_dir))

    seen: set[str] = set()
    digests: dict[str, str] = {}
    total_bytes = 0
    try:
        for item in items:
            relative = safe_relative_path(item.filename)
            key = relative.as_posix().casefold()
            if key in seen:
                raise ValueError(f"duplicate upload path: {key!r}")
            seen.add(key)

            destination = temp_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                descriptor = os.open(
                    destination,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o644,
                )
            except FileExistsError as exc:
                raise ValueError(f"duplicate upload path: {key!r}") from exc
            try:
                handle = os.fdopen(descriptor, "wb")
            except BaseException:
                os.close(descriptor)
                raise
            digest = hashlib.sha256()
            with handle:
                while chunk := item.stream.read(CHUNK_SIZE):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise ValueError(
                            f"upload exceeds the {max_bytes}-byte quota"
                        )
                    digest.update(chunk)
                    handle.write(chunk)
            digests[relative.as_posix()] = digest.hexdigest()
    except BaseException:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise

    return temp_root, _collapse_single_directory(temp_root), digests


def stage_uploads(
    items: Sequence[UploadItem],
    upload_dir: Path,
    *,
    max_files: int,
    max_bytes: int,
) -> tuple[Path, Path]:
    """Stage uploads without digests; see :func:`stage_uploads_with_digests`."""

    temp_root, bundle_root, _digests = stage_uploads_with_digests(
        items, upload_dir, max_files=max_files, max_bytes=max_bytes
    )
    return temp_root, bundle_root


def _collapse_single_directory(root: Path) -> Path:
    current = root
    while True:
        entries = list(current.iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            return current
        current = entries[0]


def resolve_under(root: Path, relative: str | Path) -> Path:
    """Resolve ``relative`` beneath ``root``, rejecting traversal and absolute paths."""

    base = root.resolve()
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError(f"path is absolute: {relative}")
    resolved = (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"path escapes {base}: {relative}")
    return resolved


def relative_to(root: Path, path: Path) -> str:
    """POSIX relative path used in ``source.path`` and ``episode.toml``."""

    return path.resolve().relative_to(root.resolve()).as_posix()


def _toml_string(value: str) -> str:
    # JSON string escaping is a valid subset of TOML basic-string escaping for
    # the text we emit (quotes, backslashes, control characters).
    return json.dumps(str(value), ensure_ascii=False)


__all__ = [
    "CHUNK_SIZE",
    "UploadItem",
    "ensure_episode_dir",
    "relative_to",
    "resolve_under",
    "safe_relative_path",
    "sha256_file",
    "sha256_file_async",
    "slugify",
    "stage_uploads",
    "stage_uploads_with_digests",
    "store_file",
    "write_episode_toml",
]
