"""Validated, content-addressed storage for show resources.

Fonts, end cards, brand images and SFX live under ``resources_dir`` as
``<show_id>/<kind>/<sha256>/<sanitized filename>``. Uploads are staged on the
same volume, copied in bounded chunks while hashing (the per-file cap is
enforced during the copy), validated, then promoted with ``os.replace``.

Every filesystem call here is blocking and is wrapped in an ``anyio`` worker
thread by the async helpers; callers in the service layer only use those.
Nothing in this module imports the API, services, repositories or ORM models.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import anyio

from app.media.probe import MediaError, ProbeResult, probe
from app.media.storage import CHUNK_SIZE, UploadItem, relative_to, resolve_under

RESOURCE_KINDS: tuple[str, ...] = ("font", "end_card", "brand", "sfx")

# Per-kind extension allowlists. SVG is deliberately absent everywhere.
KIND_EXTENSIONS: dict[str, frozenset[str]] = {
    "font": frozenset({".ttf", ".otf", ".ttc"}),
    "end_card": frozenset({".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm"}),
    "brand": frozenset({".png", ".jpg", ".jpeg", ".webp"}),
    "sfx": frozenset(
        {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aif", ".aiff", ".opus"}
    ),
}

EXTENSION_MIME: dict[str, str] = {
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".ttc": "font/collection",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
    ".opus": "audio/opus",
}

EXTENSION_FAMILY: dict[str, str] = {
    ".ttf": "font",
    ".otf": "font",
    ".ttc": "font",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".mp4": "video",
    ".mov": "video",
    ".webm": "video",
    ".wav": "audio",
    ".flac": "audio",
    ".mp3": "audio",
    ".ogg": "audio",
    ".m4a": "audio",
    ".aif": "audio",
    ".aiff": "audio",
    ".opus": "audio",
}

# ffprobe format_name tokens accepted for an extension. The probe is the
# content check: a PNG renamed .mp4 is a png_pipe, not an MP4.
_FORMAT_TOKENS: dict[str, tuple[str, ...]] = {
    ".png": ("png",),
    ".jpg": ("jpeg", "image2"),
    ".jpeg": ("jpeg", "image2"),
    ".webp": ("webp",),
    ".mp4": ("mp4",),
    ".mov": ("mov", "mp4"),
    ".webm": ("matroska", "webm"),
    ".wav": ("wav",),
    ".flac": ("flac",),
    ".mp3": ("mp3",),
    ".ogg": ("ogg",),
    ".m4a": ("mp4", "m4a"),
    ".aif": ("aiff",),
    ".aiff": ("aiff",),
    ".opus": ("ogg", "opus"),
}

# Keys the validator writes into ``details``. Caller-supplied details may not
# use them, and an update keeps them when replacing the caller's metadata.
VALIDATED_DETAIL_KEYS: frozenset[str] = frozenset(
    {"family", "subfamily", "version", "duration_s", "width", "height",
     "sample_rate", "channels"}
)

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


class ResourceError(ValueError):
    """A resource upload cannot be staged, validated or promoted."""


class ResourceTooLargeError(ResourceError):
    """The payload exceeds the configured per-file cap (mapped to 413)."""


class UnsupportedResourceError(ResourceError):
    """The extension or the file content is not accepted (mapped to 415)."""


class InvalidResourceError(ResourceError):
    """The upload is structurally invalid (mapped to 422)."""


class ThumbnailError(ResourceError):
    """A preview could not be produced from the stored blob (mapped to 415)."""


# Preview cache under the resources root. It is keyed by the blob hash, so a
# replaced resource and an archived revision never share a stale preview.
THUMBNAIL_DIR = ".thumbs"
THUMBNAIL_MAX_WIDTH = 480
# A malformed container can make ffmpeg hang; the API request must be bounded.
_THUMBNAIL_TIMEOUT_S = 120.0


@dataclass(frozen=True, slots=True)
class StagedResource:
    """One upload copied into the staging area and hashed while copying."""

    directory: Path
    path: Path
    filename: str
    display_name: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ValidatedResource:
    """The MIME type and metadata proved by the staged file's content."""

    mime: str
    details: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PromotedResource:
    """A blob in its content-addressed home (an existing duplicate is reused)."""

    path: Path
    storage_path: str


def resource_extension(filename: str) -> str:
    """The lowercased final suffix of the upload name ('' when there is none)."""

    base = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
    return Path(base).suffix.lower()


def display_filename(filename: str) -> str:
    """The row's display name: the basename, without control characters."""

    base = str(filename).replace("\\", "/").rsplit("/", 1)[-1].strip()
    cleaned = "".join(
        char for char in base if ord(char) >= 32 and ord(char) != 127
    )
    return cleaned[:255] or "resource"


def safe_resource_filename(filename: str, *, fallback: str = "resource") -> str:
    """One safe path component for the stored blob.

    Only the basename survives, so a hostile upload name can never become a
    directory. Unicode word characters (Hebrew names included) are kept;
    separators, control characters and Windows-forbidden characters become
    ``-`` and reserved device names are prefixed.
    """

    base = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, suffix = base.rpartition(".")
    if not dot:
        stem, suffix = base, ""
    stem = re.sub(r"[^\w.-]+", "-", stem, flags=re.UNICODE).strip(" .-_")[:120]
    suffix = re.sub(r"[^\w]+", "", suffix, flags=re.UNICODE)[:16]
    if not stem:
        stem = fallback
    name = f"{stem}.{suffix}" if suffix else stem
    if name.split(".", 1)[0].rstrip(" .").casefold() in _RESERVED_NAMES:
        name = f"resource-{name}"
    return name


def storage_relative_path(
    show_id: UUID, kind: str, sha256: str, filename: str
) -> str:
    """The POSIX-relative blob path stored on the row."""

    return f"{show_id}/{kind}/{sha256}/{filename}"


def resolve_resource_path(resources_dir: Path, relative: str) -> Path:
    """Resolve a stored relative path, rejecting traversal and absolutes."""

    return resolve_under(resources_dir, relative)


async def stage_resource(
    resources_dir: Path, upload: UploadItem, *, max_bytes: int
) -> StagedResource:
    """Copy and hash an upload into ``<resources_dir>/.staging/<uuid>/``."""

    return await anyio.to_thread.run_sync(
        partial(
            _stage_resource,
            Path(resources_dir),
            upload,
            max_bytes=max_bytes,
        )
    )


def _stage_resource(
    resources_dir: Path, upload: UploadItem, *, max_bytes: int
) -> StagedResource:
    root = resources_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    staging_root = resolve_under(root, ".staging")
    staging_root.mkdir(parents=True, exist_ok=True)
    directory = staging_root / uuid4().hex
    directory.mkdir()

    filename = safe_resource_filename(upload.filename)
    target = directory / filename
    digest = hashlib.sha256()
    size = 0
    try:
        with target.open("xb") as handle:
            while chunk := upload.stream.read(CHUNK_SIZE):
                size += len(chunk)
                if size > max_bytes:
                    raise ResourceTooLargeError(
                        f"resource exceeds the {max_bytes}-byte limit"
                    )
                digest.update(chunk)
                handle.write(chunk)
        if size == 0:
            raise InvalidResourceError("the uploaded resource is empty")
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise

    return StagedResource(
        directory=directory,
        path=target,
        filename=filename,
        display_name=display_filename(upload.filename),
        sha256=digest.hexdigest(),
        size_bytes=size,
    )


async def validate_resource(
    kind: str,
    extension: str,
    staged: StagedResource,
    details: dict[str, Any],
) -> ValidatedResource:
    """Probe/parse the staged file and merge the proved facts into ``details``."""

    return await anyio.to_thread.run_sync(
        partial(
            _validate_resource,
            kind,
            extension,
            staged.path,
            details,
        )
    )


def _validate_resource(
    kind: str,
    extension: str,
    path: Path,
    details: dict[str, Any],
) -> ValidatedResource:
    allowed = KIND_EXTENSIONS.get(kind)
    if allowed is None:
        raise InvalidResourceError(f"unknown resource kind {kind!r}")
    if extension not in allowed:
        label = extension or "a file without an extension"
        raise UnsupportedResourceError(
            f"{label} is not accepted for a {kind} resource"
        )

    merged = dict(details)
    family = EXTENSION_FAMILY[extension]
    if family == "font":
        merged.update(_font_details(path))
    else:
        merged.update(_media_details(family, _probe(path, extension)))
    return ValidatedResource(mime=EXTENSION_MIME[extension], details=merged)


def _probe(path: Path, extension: str) -> ProbeResult:
    try:
        result = probe(path)
    except MediaError as exc:
        raise UnsupportedResourceError(str(exc)) from exc

    if not any(token in result.format_name for token in _FORMAT_TOKENS[extension]):
        raise UnsupportedResourceError(
            f"the file content does not match a {extension} document"
        )

    family = EXTENSION_FAMILY[extension]
    if family in {"image", "video"} and result.video is None:
        raise UnsupportedResourceError("the file has no decodable video stream")
    if family == "audio" and result.audio is None:
        raise UnsupportedResourceError("the file has no audio stream")
    return result


def _media_details(family: str, result: ProbeResult) -> dict[str, Any]:
    if family == "image":
        video = result.video
        return {"width": video.width, "height": video.height} if video else {}
    if family == "video":
        details: dict[str, Any] = {"duration_s": result.duration_s}
        if result.video is not None:
            details["width"] = result.video.width
            details["height"] = result.video.height
        return details
    audio = result.audio
    details = {"duration_s": result.duration_s}
    if audio is not None:
        details["sample_rate"] = audio.sample_rate
        details["channels"] = audio.channels
    return details


def _font_details(path: Path) -> dict[str, Any]:
    from fontTools.ttLib import TTFont

    # Pass an owned handle: TTFont leaves a path it opened itself dangling when
    # parsing fails, and on Windows that keeps the staged file undeletable.
    with path.open("rb") as handle:
        try:
            font = TTFont(handle, fontNumber=_font_number(path), lazy=True)
        except Exception as exc:  # noqa: BLE001 - fontTools raises many types
            raise UnsupportedResourceError(
                f"the font could not be parsed: {exc}"
            ) from exc
        try:
            name_table = font["name"]
            details = {
                "family": name_table.getDebugName(1) or "",
                "subfamily": name_table.getDebugName(2) or "",
                "version": name_table.getDebugName(5) or "",
            }
        except Exception as exc:  # noqa: BLE001 - missing/invalid name table
            raise UnsupportedResourceError(
                f"the font has no readable name table: {exc}"
            ) from exc
        finally:
            font.close()
    return {key: value for key, value in details.items() if value}


def _font_number(path: Path) -> int:
    """First face for a TrueType collection; the only face otherwise."""

    with path.open("rb") as handle:
        return 0 if handle.read(4) == b"ttcf" else -1


async def promote_resource(
    resources_dir: Path,
    staged: StagedResource,
    *,
    show_id: UUID,
    kind: str,
) -> PromotedResource:
    """Move the staged blob into its content-addressed home, reusing a duplicate."""

    return await anyio.to_thread.run_sync(
        partial(
            _promote_resource,
            Path(resources_dir),
            staged,
            show_id=show_id,
            kind=kind,
        )
    )


def _promote_resource(
    resources_dir: Path,
    staged: StagedResource,
    *,
    show_id: UUID,
    kind: str,
) -> PromotedResource:
    root = resources_dir.resolve()
    blob_relative = f"{show_id}/{kind}/{staged.sha256}"
    blob_dir = resolve_under(root, blob_relative)

    if blob_dir.is_dir():
        existing = sorted(path for path in blob_dir.iterdir() if path.is_file())
        if existing:
            # Identical bytes already live here: discard the staging copy.
            return PromotedResource(
                path=existing[0],
                storage_path=relative_to(root, existing[0]),
            )

    blob_dir.mkdir(parents=True, exist_ok=True)
    target = blob_dir / staged.filename
    os.replace(staged.path, target)
    return PromotedResource(
        path=target,
        storage_path=storage_relative_path(
            show_id, kind, staged.sha256, staged.filename
        ),
    )


async def discard_staging(staged: StagedResource) -> None:
    """Remove the staging directory; safe to call after promotion or failure."""

    await anyio.to_thread.run_sync(partial(_discard_staging, staged))


def _discard_staging(staged: StagedResource) -> None:
    shutil.rmtree(staged.directory, ignore_errors=True)


async def discard_blob(promoted: PromotedResource) -> None:
    """Delete a promoted blob that no row references, and its empty sha dir."""

    await anyio.to_thread.run_sync(partial(_discard_blob, promoted))


def _discard_blob(promoted: PromotedResource) -> None:
    try:
        promoted.path.unlink(missing_ok=True)
    except OSError:
        return
    # Only an empty directory is removed: a blob another row references keeps
    # its directory (and file).
    with suppress(OSError):
        promoted.path.parent.rmdir()


def thumbnail_path(resources_dir: Path, sha256: str) -> Path:
    """The cached preview for one blob hash, resolved under the resources root."""

    return resolve_under(Path(resources_dir), f"{THUMBNAIL_DIR}/{sha256}.jpg")


async def write_resource_thumbnail(
    resources_dir: Path, source: Path, sha256: str
) -> Path:
    """Return the JPEG preview of ``source``, producing and caching it if absent."""

    return await anyio.to_thread.run_sync(
        partial(_write_resource_thumbnail, Path(resources_dir), Path(source), sha256)
    )


def _write_resource_thumbnail(
    resources_dir: Path, source: Path, sha256: str
) -> Path:
    target = thumbnail_path(resources_dir, sha256)
    if target.is_file() and target.stat().st_size > 0:
        return target
    if not source.is_file():
        raise ThumbnailError("the resource file is missing")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{uuid4().hex}.jpg"
    argv = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(source),
        "-frames:v",
        "1",
        # Never upscale, and cap the preview at a bounded width.
        "-vf",
        f"scale='min({THUMBNAIL_MAX_WIDTH},iw)':-2",
        "-q:v",
        "3",
        str(temporary),
    ]
    try:
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                check=False,
                timeout=_THUMBNAIL_TIMEOUT_S,
            )
        except FileNotFoundError as exc:
            raise ThumbnailError("ffmpeg was not found on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise ThumbnailError("the preview took too long to build") from exc
        except OSError as exc:
            raise ThumbnailError("ffmpeg could not be run") from exc
        if (
            completed.returncode != 0
            or not temporary.is_file()
            or temporary.stat().st_size == 0
        ):
            # Never surface ffmpeg's stderr: it names the host path.
            raise ThumbnailError("the resource could not be decoded into a preview")
        os.replace(temporary, target)
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)
    return target


__all__ = [
    "EXTENSION_FAMILY",
    "EXTENSION_MIME",
    "KIND_EXTENSIONS",
    "RESOURCE_KINDS",
    "THUMBNAIL_DIR",
    "THUMBNAIL_MAX_WIDTH",
    "VALIDATED_DETAIL_KEYS",
    "InvalidResourceError",
    "PromotedResource",
    "ResourceError",
    "ResourceTooLargeError",
    "StagedResource",
    "ThumbnailError",
    "UnsupportedResourceError",
    "ValidatedResource",
    "discard_blob",
    "discard_staging",
    "display_filename",
    "promote_resource",
    "resolve_resource_path",
    "resource_extension",
    "safe_resource_filename",
    "stage_resource",
    "storage_relative_path",
    "thumbnail_path",
    "validate_resource",
    "write_resource_thumbnail",
]
