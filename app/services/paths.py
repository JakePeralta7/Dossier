"""Safe episode-relative paths shared by analysis services and playback.

``source.path`` is relative to its ``source.root`` (the dataset for managed
episodes, or a configured read-only media root for reference episodes). The
writable episode workspace is recorded on ``episode.workspace``; legacy rows
fall back to the nearest ancestor that contains an ``episode.toml``. Every
analysis artifact (``analysis/``, thumbnails) lives in the workspace. Nothing
here touches the database or the API, so both a service and a router helper can
use it without breaking the layer contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from app.core.exceptions import InvalidMediaError, InvalidOperationError
from app.media.bundle import SPEC_NAME
from app.media.roots import resolve_source_path
from app.media.storage import resolve_under
from app.models.episode import Episode
from app.models.source import Source


class SourcePathLike(Protocol):
    """Anything carrying a media root name and a root-relative path."""

    @property
    def root(self) -> str: ...

    @property
    def path(self) -> str: ...


def find_episode_root(
    datasets_dir: Path, sources: Sequence[Source]
) -> Path | None:
    """Return the first source's nearest ancestor with an ``episode.toml``."""

    base = datasets_dir.resolve()
    for source in sources:
        try:
            path = resolve_under(base, source.path)
        except ValueError:
            continue
        for parent in (path.parent, *path.parents):
            if not parent.is_relative_to(base):
                break
            if (parent / SPEC_NAME).is_file():
                return parent
    return None


def workspace_root(
    datasets_dir: Path, episode: Episode, sources: Sequence[Source]
) -> Path | None:
    """Return the writable episode directory.

    New episodes record it on the row, so a reference episode whose media lives
    on a read-only NAS mount still writes analysis and labels locally. Legacy
    rows without a workspace fall back to the manifest walk.
    """

    if episode.workspace:
        try:
            return resolve_under(datasets_dir, episode.workspace)
        except ValueError as exc:
            raise InvalidOperationError(
                f"episode workspace is outside the dataset: {episode.workspace}"
            ) from exc
    return find_episode_root(datasets_dir, sources)


def require_workspace(
    datasets_dir: Path, episode: Episode, sources: Sequence[Source]
) -> Path:
    """Like :func:`workspace_root` but raises a domain error when absent."""

    root = workspace_root(datasets_dir, episode, sources)
    if root is None:
        raise InvalidOperationError(
            "the episode has no workspace; re-ingest it to create one"
        )
    return root


def require_episode_root(
    datasets_dir: Path, sources: Sequence[Source]
) -> Path:
    """Like :func:`find_episode_root` but raises a domain error when absent."""

    root = find_episode_root(datasets_dir, sources)
    if root is None:
        raise InvalidOperationError(
            "the episode has no stored bundle root; re-ingest it with a manifest"
        )
    return root


def source_file(datasets_dir: Path, source: SourcePathLike) -> Path:
    """Resolve one stored source, rejecting traversal and missing files."""

    try:
        path = resolve_source_path(datasets_dir, source.root, source.path)
    except (ValueError, InvalidOperationError) as exc:
        raise InvalidOperationError(
            f"source path is outside its media root: {source.path}"
        ) from exc
    if not path.is_file():
        raise InvalidMediaError(f"source file is missing: {source.path}")
    return path


def audio_cache_file(root: Path, source_id: object) -> Path:
    """A local, derived copy of one embedded speaker stream."""

    return analysis_file(root, "audio", f"{source_id}.flac")


def analysis_dir(root: Path) -> Path:
    """``<episode>/analysis``; creation is the caller's (threaded) job."""

    return root / "analysis"


def analysis_file(root: Path, *parts: str) -> Path:
    """A file below ``<episode>/analysis``; ``parts`` must stay relative."""

    return analysis_dir(root).joinpath(*parts)


def labels_dir(root: Path) -> Path:
    """``<episode>/labels``: the exportable, human-confirmed ground truth."""

    return root / "labels"


def thumbnail_file(root: Path, track_id: object) -> Path:
    return analysis_file(root, "thumbs", f"{track_id}.jpg")


__all__ = [
    "analysis_dir",
    "analysis_file",
    "audio_cache_file",
    "find_episode_root",
    "labels_dir",
    "require_episode_root",
    "require_workspace",
    "source_file",
    "thumbnail_file",
    "workspace_root",
]
